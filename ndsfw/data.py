"""Data pipelines.

CIFAR-10/100: whole dataset kept on the GPU, augmentation (RandomCrop(32, padding=4) on raw pixels + horizontal
flip) done on the GPU with a per-step seeded generator -> exactly reproducible after resume.
ImageNet: torchvision ImageFolder (train/ and val/ with one sub-folder per class), standard
RandomResizedCrop(224)+flip / Resize(256)+CenterCrop(224), resumable distributed batch sampler.
"""
import os
import numpy as np
import torch
import torch.nn.functional as F

STATS = {
    # Torch-Pruning / DepGraph normalisation (the official pretrained checkpoints were trained with these)
    'cifar10': ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    'cifar100': ((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761)),
    'imagenet': ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
}


# ============================================================================ CIFAR (GPU resident)
def _load_cifar_numpy(name, root):
    import torchvision
    cls = torchvision.datasets.CIFAR10 if name == 'cifar10' else torchvision.datasets.CIFAR100
    tr = cls(root, train=True, download=True)
    te = cls(root, train=False, download=True)
    return (tr.data, np.array(tr.targets)), (te.data, np.array(te.targets))


class CifarGPU:
    def __init__(self, name, root, device, batch_size, rank=0, world=1, val_size=0, split_seed=12345, norm='default'):
        (xtr, ytr), (xte, yte) = _load_cifar_numpy(name, root)
        to_t = lambda x: torch.from_numpy(x).permute(0, 3, 1, 2).contiguous()   # uint8 NCHW
        Xtr, Ytr, Xte, Yte = to_t(xtr), torch.from_numpy(ytr), to_t(xte), torch.from_numpy(yte)
        if val_size:    # optional held-out split of the training set (for hyper-parameter tuning)
            perm = torch.from_numpy(np.random.RandomState(split_seed).permutation(len(Xtr)))
            va, tr = perm[:val_size], perm[val_size:]
            self.Xva, self.Yva = Xtr[va].to(device), Ytr[va].to(device)
            Xtr, Ytr = Xtr[tr], Ytr[tr]
        else:
            self.Xva = self.Yva = None
        self.Xtr, self.Ytr = Xtr.to(device), Ytr.to(device)
        self.Xte, self.Yte = Xte.to(device), Yte.to(device)
        m, s = STATS[name] if norm == 'default' else ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.mean = torch.tensor(m, device=device).view(1, 3, 1, 1)
        self.std = torch.tensor(s, device=device).view(1, 3, 1, 1)
        self.dev, self.bs, self.rank, self.world = device, batch_size, rank, world
        assert batch_size % world == 0, 'global batch size must be divisible by world size'
        self.N = len(self.Xtr)
        self.steps_per_epoch = self.N // batch_size       # drop_last=True (as torch DataLoader in DepGraph)
        self.num_classes = 10 if name == 'cifar10' else 100

    def norm(self, x_uint8):
        return (x_uint8.float() / 255 - self.mean) / self.std

    def augment(self, x, gen):
        """RandomCrop(32, padding=4) with zero padding on raw pixels + RandomHorizontalFlip."""
        n = x.size(0)
        xp = F.pad(x, (4, 4, 4, 4))
        i = torch.randint(0, 9, (n,), device=self.dev, generator=gen)
        j = torch.randint(0, 9, (n,), device=self.dev, generator=gen)
        ar = torch.arange(32, device=self.dev)
        xp = xp[torch.arange(n, device=self.dev).view(n, 1, 1, 1), torch.arange(3, device=self.dev).view(1, 3, 1, 1),
                (i.view(n, 1) + ar).view(n, 1, 32, 1), (j.view(n, 1) + ar).view(n, 1, 1, 32)]
        flip = torch.rand(n, device=self.dev, generator=gen) < 0.5
        return torch.where(flip.view(n, 1, 1, 1), xp.flip(3), xp)

    def epoch_iter(self, epoch, start_step, seed):
        g = torch.Generator().manual_seed(seed * 100003 + epoch)
        perm = torch.randperm(self.N, generator=g).to(self.dev)
        per = self.bs // self.world
        gen = torch.Generator(device=self.dev)
        for s in range(start_step, self.steps_per_epoch):
            idx = perm[s * self.bs:(s + 1) * self.bs][self.rank * per:(self.rank + 1) * per]
            gen.manual_seed(((seed * 1000003 + epoch) * 100003 + s) * 16 + self.rank)
            x = self.norm(self.augment(self.Xtr[idx].float(), gen))
            yield x, self.Ytr[idx]

    def eval_batches(self, split, bs=1000):
        X, Y = (self.Xte, self.Yte) if split == 'test' else (self.Xva, self.Yva)
        if X is None:
            return
        n = len(X)
        lo, hi = n * self.rank // self.world, n * (self.rank + 1) // self.world
        for i in range(lo, hi, bs):
            yield self.norm(X[i:min(i + bs, hi)].float()), Y[i:min(i + bs, hi)]


# ============================================================================ ImageNet (ImageFolder)
class ImageNetLoader:
    def __init__(self, root, device, batch_size, workers=8, rank=0, world=1):
        import torchvision.transforms as T
        from torchvision.datasets import ImageFolder
        m, s = STATS['imagenet']
        self.train_set = ImageFolder(os.path.join(root, 'train'), T.Compose([
            T.RandomResizedCrop(224), T.RandomHorizontalFlip(), T.ToTensor(), T.Normalize(m, s)]))
        self.val_set = ImageFolder(os.path.join(root, 'val'), T.Compose([
            T.Resize(256), T.CenterCrop(224), T.ToTensor(), T.Normalize(m, s)]))
        assert batch_size % world == 0
        self.dev, self.bs, self.rank, self.world, self.workers = device, batch_size, rank, world, workers
        self.N = len(self.train_set)
        self.steps_per_epoch = self.N // batch_size
        self.num_classes = len(self.train_set.classes)
        self.Xva = None

    def epoch_iter(self, epoch, start_step, seed):
        g = torch.Generator().manual_seed(seed * 100003 + epoch)
        perm = torch.randperm(self.N, generator=g)
        per = self.bs // self.world
        batches = [perm[s * self.bs:(s + 1) * self.bs][self.rank * per:(self.rank + 1) * per].tolist()
                   for s in range(start_step, self.steps_per_epoch)]
        if not batches:
            return
        dl = torch.utils.data.DataLoader(self.train_set, batch_sampler=batches, num_workers=self.workers,
                                         pin_memory=True, prefetch_factor=4 if self.workers else None)
        for x, y in dl:
            yield x.to(self.dev, non_blocking=True), y.to(self.dev, non_blocking=True)

    def eval_batches(self, split, bs=250):
        if split != 'test':
            return
        idx = list(range(self.rank, len(self.val_set), self.world))
        sub = torch.utils.data.Subset(self.val_set, idx)
        dl = torch.utils.data.DataLoader(sub, batch_size=bs, num_workers=self.workers, pin_memory=True)
        for x, y in dl:
            yield x.to(self.dev, non_blocking=True), y.to(self.dev, non_blocking=True)


def build_data(cfg, device, rank, world):
    if cfg.dataset in ('cifar10', 'cifar100'):
        return CifarGPU(cfg.dataset, cfg.data_root, device, cfg.batch_size, rank, world, cfg.val_size,
                        norm=cfg.data_norm)
    if cfg.dataset == 'imagenet':
        return ImageNetLoader(cfg.data_root, device, cfg.batch_size, cfg.workers, rank, world)
    raise ValueError(cfg.dataset)
