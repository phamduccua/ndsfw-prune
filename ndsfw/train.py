"""ND-SFW training entry point.

Single GPU :  python -m ndsfw.train --config configs/cifar10_resnet56_2.11x.yaml --seed 0
Multi GPU  :  torchrun --nproc_per_node=4 -m ndsfw.train --config configs/imagenet_resnet50_2x.yaml
Colab + HF :  python -m ndsfw.train --config ... --hub_repo <user>/ndsfw-runs     (auto-resume from the Hub)

Every option can be given in the YAML config and overridden on the command line.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
import yaml

from .data import build_data
from .models import INPUT_SIZE, build_model
from .convert import load_init
from .optim import build_optimizer
from .pruner import NDSFW
from .surgery import CostModel, resize_to_widths, unit_widths


# =============================================================================== config
def get_args(argv=None):
    p = argparse.ArgumentParser(description='ND-SFW: channel pruning with nested-domain stochastic Frank-Wolfe')
    p.add_argument('--config', default=None)
    # experiment
    p.add_argument('--dataset', default='cifar10', choices=['cifar10', 'cifar100', 'imagenet'])
    p.add_argument('--arch', default='resnet56')
    p.add_argument('--method', default='ndsfw', choices=['ndsfw', 'dense'])
    p.add_argument('--pretrained', type=int, default=1, help='start from the official pretrained model')
    p.add_argument('--init_ckpt', default=None, help='start from this checkpoint instead (e.g. the baseline\'s own '
                   'starting model, for protocol-matched comparisons)')
    p.add_argument('--init_format', default='state_dict', choices=['state_dict', 'resrep_hdf5'])
    p.add_argument('--tv_weights', default='V1', choices=['V1', 'V2'], help='torchvision ResNet-50 weights')
    p.add_argument('--data_norm', default='default', choices=['default', 'half'],
                   help='CIFAR normalisation: default = Torch-Pruning stats; half = (0.5, 0.5) as in ResRep')
    p.add_argument('--data_root', default='./data')
    p.add_argument('--val_size', type=int, default=0, help='CIFAR: hold out N training images for tuning')
    p.add_argument('--eval_test', type=int, default=1,
                   help='0 = never evaluate on the test set (hyper-parameter selection runs stay blind to test)')
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--seed', type=int, default=0)
    # optimisation of the non-FW parameters
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch_size', type=int, default=128, help='GLOBAL batch size (split over GPUs)')
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--optimizer', default='sgd', choices=['sgd', 'adamw'])
    p.add_argument('--adam_beta1', type=float, default=0.9)
    p.add_argument('--adam_beta2', type=float, default=0.999)
    p.add_argument('--lr_schedule', default='cosine', choices=['cosine', 'warmup_cosine', 'piecewise'],
                   help='cosine: cosine over all steps (x linear warmup factor); warmup_cosine: linear warmup for '
                   'warmup_epochs, then cosine over the remaining epochs (ATO / HALP style)')
    p.add_argument('--lr_segments', default='', help='piecewise: "start:lr:m1,m2;start:lr:m1,m2" (epochs, '
                   'milestones absolute) e.g. "0:0.01:60,80;100:0.01:160,180" = two DepGraph-style cycles')
    p.add_argument('--lr_gamma', type=float, default=0.1)
    p.add_argument('--warmup_epochs', type=float, default=0.0)
    p.add_argument('--weight_decay', type=float, default=5e-4)
    p.add_argument('--bn_weight_decay', type=float, default=0.0)
    p.add_argument('--momentum', type=float, default=0.9)
    p.add_argument('--nesterov', type=int, default=0)
    p.add_argument('--label_smoothing', type=float, default=0.0)
    p.add_argument('--mixup_alpha', type=float, default=0.0, help='mixup Beta(a, a); 0 = off')
    p.add_argument('--amp', default='bf16', choices=['none', 'bf16'], help='autocast dtype for training forward')
    p.add_argument('--channels_last', type=int, default=0)
    # pruning target
    p.add_argument('--speedup', type=float, default=None, help='target FLOPs reduction; sets keep = 1/speedup')
    p.add_argument('--keep', type=float, default=0.5, help='fraction of FLOPs (cost=flops) or channels kept')
    p.add_argument('--target_macs', type=float, default=None,
                   help='target MACs (in G) of the pruned net as counted by Torch-Pruning; overrides keep/speedup '
                   '(used to match the MACs a baseline actually reached)')
    p.add_argument('--budget', default='global', choices=['global', 'layer'])
    p.add_argument('--cost', default='flops', choices=['flops', 'count'])
    p.add_argument('--min_frac', type=float, default=0.05)
    p.add_argument('--prune_start', type=float, default=0.0, help='epoch')
    p.add_argument('--prune_end', type=float, default=40.0, help='epoch')
    p.add_argument('--shrink_every', type=int, default=50, help='steps between support updates')
    # Frank-Wolfe
    p.add_argument('--fw_lr', type=float, default=0.003, help='gamma_0')
    p.add_argument('--fw_tau', type=float, default=5.0)
    p.add_argument('--fw_kfrac', type=float, default=0.5)
    p.add_argument('--fw_rho', type=float, default=0.9, help='momentum of the gradient estimator d (rho_0)')
    p.add_argument('--fw_rho_schedule', default='const', choices=['const', 'coupled'],
                   help='const: rho_t = fw_rho. coupled: 1 - rho_t = (1 - fw_rho) * (gamma_t/gamma_0)^fw_rho_power '
                   '(gamma_t without warm-up), capped at fw_rho_max, so that rho_t -> 1 as gamma_t -> 0 '
                   '(needed for exact convergence, see ndsfw-theory/Momentum.lean)')
    p.add_argument('--fw_rho_power', type=float, default=2.0 / 3.0)
    p.add_argument('--fw_rho_max', type=float, default=0.999)
    p.add_argument('--fw_eps', type=float, default=0.02)
    p.add_argument('--freq_decay', type=float, default=0.999)
    p.add_argument('--fw_warmup', type=int, default=1, help='ramp gamma over the first epoch')
    p.add_argument('--natural_death', default='never', choices=['never', 'before_end'],
                   help='never: remove a channel only after it left the support and drained (budget schedule '
                   'controls pruning, exact final budget); before_end: also remove in-support channels whose norm '
                   'falls below fw_eps before T_end (v6 behaviour; ablation only)')
    # bookkeeping
    p.add_argument('--out_dir', default='./runs')
    p.add_argument('--run_name', default=None)
    p.add_argument('--table', default='', help='label for bench/collect.py (e.g. table1_scratch)')
    p.add_argument('--pair', default='', help='baseline this run is protocol-matched to (e.g. depgraph)')
    p.add_argument('--resume', default='auto', choices=['auto', 'no'])
    p.add_argument('--ckpt_every_min', type=float, default=15.0)
    p.add_argument('--eval_every', type=int, default=1, help='epochs')
    p.add_argument('--log_every', type=int, default=200, help='steps')
    p.add_argument('--hub_repo', default=None, help='HF model repo for results/weights (private)')
    p.add_argument('--hub_every_min', type=float, default=30.0)
    p.add_argument('--hub_squash_every', type=int, default=20)
    p.add_argument('--overwrite', type=int, default=0,
                   help='1 = discard any existing run with this name (local dir AND its folder in --hub_repo) and start '
                   'from scratch. Needed after changing the method/config of an existing run name.')
    p.add_argument('--on_mismatch', default='error', choices=['error', 'overwrite'],
                   help='an existing checkpoint made with DIFFERENT settings: error (default) or overwrite = delete it '
                   '(local + Hub) and start fresh. Checkpoints with identical settings are always resumed, so '
                   '"overwrite" is safe to keep on across Colab restarts.')
    p.add_argument('--max_steps_per_epoch', type=int, default=0, help='debug only')
    p.add_argument('--check_compact', type=int, default=0, help='assert outputs unchanged by surgery')
    p.add_argument('--deterministic', type=int, default=0, help='bit-reproducible runs (slower cuDNN algorithms)')
    p.add_argument('--debug_stop_step', type=int, default=0, help='debug: exit (as if killed) after this step')

    argv = sys.argv[1:] if argv is None else argv
    pre, _ = p.parse_known_args(argv)
    if pre.config:
        with open(pre.config) as f:
            cfg = yaml.safe_load(f) or {}
        unknown = set(cfg) - {a.dest for a in p._actions}
        if unknown:
            raise ValueError(f'unknown keys in {pre.config}: {sorted(unknown)}')
        p.set_defaults(**cfg)
    args = p.parse_args(argv)
    if args.init_ckpt:
        args.init_ckpt = args.init_ckpt.format(seed=args.seed)   # e.g. the baseline's own run with the same seed
    if args.speedup:
        args.keep = 1.0 / args.speedup
    if args.run_name is None:
        stem = os.path.splitext(os.path.basename(args.config))[0] if args.config else \
            f'{args.dataset}_{args.arch}_{args.method}_k{args.keep:.3f}'
        args.run_name = f'{stem}_s{args.seed}'
    return args


# options that do not change the experiment (allowed to differ when resuming)
BOOKKEEPING = {'config', 'data_root', 'workers', 'out_dir', 'run_name', 'resume', 'ckpt_every_min', 'eval_every',
               'log_every', 'hub_repo', 'hub_every_min', 'hub_squash_every', 'max_steps_per_epoch', 'check_compact',
               'debug_stop_step', 'overwrite', 'on_mismatch', 'init_ckpt', 'table', 'pair', 'eval_test'}


# options introduced after runs were started: a checkpoint without the key was produced with this value
# (natural_death is deliberately NOT listed: checkpoints without it used the old removal rule)
LEGACY_DEFAULTS = {'fw_rho_schedule': 'const', 'fw_rho_power': 2.0 / 3.0, 'fw_rho_max': 0.999}


# =============================================================================== schedules
class Schedules:
    def __init__(self, a, spe):
        self.a, self.spe = a, spe
        self.total = a.epochs * spe
        self.t_start = int(a.prune_start * spe)
        self.t_end = int(a.prune_end * spe)
        self.L = math.ceil(math.log(a.fw_tau / a.fw_eps) / a.fw_lr)
        self.t_const_end = self.t_end + self.L
        self._kappa = None
        self.segments = []
        if a.lr_schedule == 'piecewise':
            for seg in a.lr_segments.split(';'):
                st, lr, ms = seg.split(':')
                self.segments.append((float(st), float(lr), [float(m) for m in ms.split(',') if m]))
            self.segments.sort()

    def lr(self, t):
        a, ep = self.a, t / self.spe
        warm = min(1.0, (t + 1) / (a.warmup_epochs * self.spe)) if a.warmup_epochs > 0 else 1.0
        if a.lr_schedule == 'cosine':
            return a.lr * warm * 0.5 * (1 + math.cos(math.pi * t / self.total))
        if a.lr_schedule == 'warmup_cosine':
            tw = a.warmup_epochs * self.spe
            if t < tw:
                return a.lr * (t + 1) / tw
            return a.lr * 0.5 * (1 + math.cos(math.pi * (t - tw) / max(1, self.total - tw)))
        st, lr0, ms = [s for s in self.segments if s[0] <= ep][-1]
        return warm * lr0 * a.lr_gamma ** sum(ep >= m for m in ms)

    def gamma(self, t):
        a = self.a
        if t < self.t_start:
            return a.fw_lr * (min(1.0, (t + 1) / self.spe) if a.fw_warmup else 1.0)
        if t <= self.t_const_end:
            return a.fw_lr
        return a.fw_lr * 0.5 * (1 + math.cos(math.pi * (t - self.t_const_end) / (self.total - self.t_const_end)))

    def gamma_nowarm(self, t):
        a = self.a
        if t <= self.t_const_end:
            return a.fw_lr
        return a.fw_lr * 0.5 * (1 + math.cos(math.pi * (t - self.t_const_end) / (self.total - self.t_const_end)))

    def rho(self, t):
        a = self.a
        if a.fw_rho_schedule == 'const':
            return a.fw_rho
        if self._kappa is None:
            # kappa_t = 1 - rho_t = max(target_t, kappa_{t-1}/(1+kappa_{t-1}), 1 - rho_max): the middle term enforces
            # the "slow decay" condition rho_{t+1}(1-rho_t) <= 1-rho_{t+1} required by the convergence theorem
            # (ndsfw-theory/Momentum.lean, noise_second_moment_tv) at every step.
            kap, prev = [], None
            for s in range(self.total + 1):
                r = max(0.0, self.gamma_nowarm(s) / a.fw_lr)
                k = max((1.0 - a.fw_rho) * r ** a.fw_rho_power, 1.0 - a.fw_rho_max)
                if prev is not None:
                    k = max(k, prev / (1.0 + prev))
                kap.append(k); prev = k
            self._kappa = kap
        return 1.0 - self._kappa[min(t, self.total)]

    def budget(self, t):
        a = self.a
        if t < self.t_start:
            return 1.0
        if t >= self.t_end:
            return a.keep
        u = (t - self.t_start) / max(1, self.t_end - self.t_start)
        return a.keep + (1 - a.keep) * (1 - u) ** 3


# =============================================================================== helpers
def setup_dist():
    if 'RANK' in os.environ and int(os.environ.get('WORLD_SIZE', 1)) > 1:
        dist.init_process_group('nccl')
        rank, world = dist.get_rank(), dist.get_world_size()
        local = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local)
        return rank, world, torch.device('cuda', local)
    return 0, 1, torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def all_sum(x, world):
    if world > 1:
        t = torch.tensor(x, dtype=torch.float64, device='cuda')
        dist.all_reduce(t)
        return t.tolist()
    return x


@torch.no_grad()
def evaluate(model, data, split, world):
    """Full-precision evaluation."""
    model.eval()
    correct = total = loss = 0.0
    for x, y in data.eval_batches(split):
        out = model(x)
        loss += F.cross_entropy(out, y, reduction='sum').item()
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    model.train()
    correct, total, loss = all_sum([correct, total, loss], world)
    return (100.0 * correct / total, loss / total) if total else (None, None)


def tp_count(model, input_size, device):
    """FLOPs/params with Torch-Pruning's counter (same tool as the DepGraph paper), if installed."""
    try:
        import torch_pruning as tp
    except ImportError:
        return None, None
    was = model.training
    model.eval()
    macs, params = tp.utils.count_ops_and_params(model, torch.zeros(1, 3, input_size, input_size, device=device))
    model.train(was)
    return float(macs), float(params)


def atomic_save(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(obj, tmp)
    os.replace(tmp, path)


# =============================================================================== main
def main(argv=None):
    a = get_args(argv)
    rank, world, dev = setup_dist()
    is_main = rank == 0
    torch.backends.cudnn.benchmark = not a.deterministic
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    amp_dtype = {'none': None, 'bf16': torch.bfloat16}[a.amp]

    run_dir = os.path.join(a.out_dir, a.run_name)
    ckpt_path = os.path.join(run_dir, 'ckpt', 'latest.pt')
    hub = None
    if is_main:
        if a.overwrite and os.path.exists(run_dir):
            import shutil
            shutil.rmtree(run_dir)
            print(f'# overwrite: removed local {run_dir}', flush=True)
        os.makedirs(run_dir, exist_ok=True)
        if a.hub_repo:
            from .hub import HubSync
            hub = HubSync(a.hub_repo, a.run_name, run_dir, every_min=a.hub_every_min, squash_every=a.hub_squash_every)
            if a.overwrite:
                hub.delete_remote()
            elif a.resume == 'auto' and not os.path.exists(ckpt_path):
                print(f'# hub: pulled checkpoint = {hub.pull()}', flush=True)
    if world > 1:
        dist.barrier()

    # ---------------- data / model ----------------
    data = build_data(a, dev, rank, world)
    spe = data.steps_per_epoch if not a.max_steps_per_epoch else min(data.steps_per_epoch, a.max_steps_per_epoch)
    sch = Schedules(a, spe)
    if a.method == 'ndsfw':
        assert sch.t_const_end < sch.total, \
            f'drain phase ends at step {sch.t_const_end} >= total {sch.total}: increase epochs or decrease prune_end'

    model = build_model(a.arch, a.dataset, pretrained=bool(a.pretrained) and a.init_ckpt is None,
                        cache_dir=os.path.join(a.out_dir, '_pretrained'), tv_weights=a.tv_weights)
    if a.init_ckpt:
        load_init(model, a.init_ckpt, a.init_format)
    model.to(dev)
    units = model.prunable_units()
    insz = INPUT_SIZE[a.dataset]
    cost = CostModel(model, units, insz, dev)
    pruner = NDSFW(model, units, cost, a, dev) if a.method == 'ndsfw' else None
    full_widths = unit_widths(model, units)
    F0, P0 = cost.flops(full_widths), cost.params(full_widths)
    tp_F0, tp_P0 = tp_count(model, insz, dev)
    if a.target_macs is not None:
        assert tp_F0 is not None, '--target_macs needs torch-pruning installed'
        # conservative conversion to our conv+linear budget: subtract the full model's non-conv/linear MACs
        # (BN/ReLU/pool, which only shrink with pruning) -> final Torch-Pruning MACs <= target
        a.keep = (a.target_macs * 1e9 - (tp_F0 - F0)) / F0

    excl = {f'{b}.{w}' for _, b, _ in units for w in ('weight', 'bias')} if pruner else set()
    opt = build_optimizer(a, model, excl)

    # ---------------- resume ----------------
    t, best, train_seconds = 0, dict(acc=-1.0, epoch=-1), 0.0
    if a.resume == 'auto' and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        assert ck['arch'] == a.arch and ck['dataset'] == a.dataset and ck['method'] == a.method
        # never silently continue a run that was produced by a different method/config
        old = {**LEGACY_DEFAULTS, **ck['args']}
        diff = {k: (old.get(k), v) for k, v in vars(a).items() if k not in BOOKKEEPING and old.get(k) != v}
        if diff and a.on_mismatch == 'error':
            raise SystemExit(f'checkpoint {ckpt_path} was made with different settings {diff}. Use '
                             f'--on_mismatch overwrite (or --overwrite 1) to discard it (also on the Hub), '
                             f'or a different --run_name.')
        if diff:
            print(f'# on_mismatch=overwrite: discarding previous run with different settings {diff}', flush=True)
            if is_main:
                import shutil
                if hub:
                    hub.delete_remote()
                shutil.rmtree(run_dir, ignore_errors=True)
                os.makedirs(run_dir, exist_ok=True)
            if world > 1:
                dist.barrier()
            ck = None
    else:
        ck = None
    if ck is not None:
        resize_to_widths(model, units, ck['widths'])
        model.load_state_dict(ck['model'])
        model.to(dev)
        opt.refresh()
        opt.load_state_dict(ck['opt'], dev)
        if pruner:
            pruner.load_state_dict(ck['pruner'])
            pruner.rebind(model)
        t, best, train_seconds = ck['t'], ck['best'], ck.get('train_seconds', 0.0)
        random.setstate(ck['py_rng']); np.random.set_state(ck['np_rng'])
        if is_main:
            print(f'# resumed from {ckpt_path} at step {t} (epoch {t // spe})', flush=True)
    else:
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    if a.channels_last:
        model.to(memory_format=torch.channels_last)

    def wrap(m):
        if world == 1:
            return m
        return torch.nn.parallel.DistributedDataParallel(m, device_ids=[dev.index], broadcast_buffers=True)
    net = wrap(model)

    def save_ckpt():
        if not is_main:
            return
        atomic_save(dict(t=t, best=best, train_seconds=train_seconds, arch=a.arch, dataset=a.dataset, method=a.method,
                         widths=unit_widths(model, units), model=model.state_dict(), opt=opt.state_dict(),
                         pruner=pruner.state_dict() if pruner else None, args=vars(a),
                         py_rng=random.getstate(), np_rng=np.random.get_state()), ckpt_path)

    if is_main:
        with open(os.path.join(run_dir, 'config.yaml'), 'w') as f:
            yaml.safe_dump(vars(a), f, sort_keys=False)
        print(json.dumps(dict(run=a.run_name, world=world, steps_per_epoch=spe, total_steps=sch.total,
                              t_start=sch.t_start, t_end=sch.t_end, L_drain=sch.L, t_const_end=sch.t_const_end,
                              keep=a.keep, flops_full=F0, tp_macs_full=tp_F0)), flush=True)

    metrics_path = os.path.join(run_dir, 'metrics.jsonl')
    last_ckpt = time.time()
    tic = time.time()
    while t < sch.total:
        epoch, start = divmod(t, spe)
        net.train()
        run_loss = torch.zeros((), device=dev); run_correct = torch.zeros((), device=dev); run_n = 0
        ep_t0 = time.time()
        for x, y in data.epoch_iter(epoch, start, a.seed):
            if t >= (epoch + 1) * spe:
                break
            # support update every `shrink_every` steps AND exactly at T_end, so that the last drop happens at
            # T_end and the drain guarantee (all dropped channels removed by T_end + L) holds
            if pruner is not None and sch.t_start <= t and (t % a.shrink_every == 0 or t == sch.t_end):
                pruner.shrink_support(sch.budget(t))
            if a.channels_last:
                x = x.contiguous(memory_format=torch.channels_last)
            if a.mixup_alpha > 0:       # mixup on the label-smoothed targets (as in ATO's training loop)
                lam = float(np.random.beta(a.mixup_alpha, a.mixup_alpha))
                perm = torch.randperm(x.size(0), device=x.device)
                x = x.mul(lam).add_(x[perm], alpha=1 - lam)
            with torch.autocast('cuda', dtype=amp_dtype, enabled=amp_dtype is not None):
                out = net(x)
                loss = F.cross_entropy(out.float(), y, label_smoothing=a.label_smoothing)
                if a.mixup_alpha > 0:
                    loss = lam * loss + (1 - lam) * F.cross_entropy(out.float(), y[perm],
                                                                    label_smoothing=a.label_smoothing)
            opt.zero_grad()
            loss.backward()
            opt.step(sch.lr(t))
            if pruner is not None:
                pruner.step(sch.gamma(t), after_end=t >= sch.t_end, rho=sch.rho(t))
            t += 1
            run_loss += loss.detach() * y.numel(); run_correct += (out.argmax(1) == y).sum(); run_n += y.numel()
            if is_main and a.log_every and t % a.log_every == 0:
                print(f'step {t}/{sch.total} ep {epoch} loss {float(run_loss) / max(run_n, 1):.4f} '
                      f'lr {sch.lr(t):.5f} gamma {sch.gamma(t):.5f} rho {sch.rho(t):.4f} budget {sch.budget(t):.3f} '
                      f'{(time.time() - tic):.0f}s', flush=True)
            if a.debug_stop_step and t == a.debug_stop_step:
                save_ckpt()
                print(f'# debug stop at step {t}', flush=True)
                sys.exit(0)
            if time.time() - last_ckpt > a.ckpt_every_min * 60:
                save_ckpt(); last_ckpt = time.time()
                if hub: hub.push()
        if t < (epoch + 1) * spe:
            continue        # loader ended early (should not happen): finish this epoch from step t

        # ---------------- end of epoch: physical surgery, eval, log, checkpoint ----------------
        compacted = False
        if pruner is not None:
            if world > 1:   # keep masks bit-identical across ranks before slicing
                for m in pruner.alive + pruner.S:
                    dist.broadcast(m, 0)
            if a.check_compact:
                model.eval()
                xb = next(data.eval_batches('test'))[0][:256]
                ref = model(xb)
            compacted = pruner.compact(model, opt.on_slice)
            if compacted:
                opt.refresh()
                if a.channels_last:
                    model.to(memory_format=torch.channels_last)
                net = wrap(model)
            if a.check_compact:
                diff = float((model(xb) - ref).abs().max())
                assert diff < 1e-3, f'surgery changed outputs by {diff}'
                model.train()
        train_seconds += time.time() - ep_t0
        tr_loss, tr_correct, tr_n = all_sum([float(run_loss), float(run_correct), float(run_n)], world)
        rec = dict(epoch=epoch, step=t, train_loss=tr_loss / max(tr_n, 1), train_acc=100 * tr_correct / max(tr_n, 1),
                   lr=sch.lr(t - 1), gamma=sch.gamma(t - 1), rho=sch.rho(t - 1), budget=sch.budget(t - 1),
                   epoch_time=time.time() - ep_t0)
        widths = unit_widths(model, units)
        rec.update(flops_frac=cost.flops(widths) / F0, params_frac=cost.params(widths) / P0)
        if pruner is not None:
            rec.update(pruner.summary())
        if (epoch + 1) % a.eval_every == 0 or t >= sch.total:
            if a.eval_test:
                rec['test_acc'], rec['test_loss'] = evaluate(model, data, 'test', world)
            if data.Xva is not None:
                rec['val_acc'], _ = evaluate(model, data, 'val', world)
            if rec.get('test_acc') is not None and rec['test_acc'] > best['acc']:
                best = dict(acc=rec['test_acc'], epoch=epoch)
        if is_main:
            print(json.dumps(rec), flush=True)
            with open(metrics_path, 'a') as f:
                f.write(json.dumps(rec) + '\n')
        save_ckpt(); last_ckpt = time.time()
        if hub: hub.push()

    # ---------------- final ----------------
    widths = unit_widths(model, units)
    test_acc, test_loss = evaluate(model, data, 'test', world) if a.eval_test else (None, None)
    val_acc = evaluate(model, data, 'val', world)[0] if data.Xva is not None else None
    tpF, tpP = tp_count(model, insz, dev)
    if is_main:
        if pruner is not None and pruner.summary()['draining']:
            print(f"# WARNING: {pruner.summary()['draining']} channels still draining at the end", flush=True)
        final = dict(run=a.run_name, test_acc_last=test_acc, test_loss_last=test_loss, val_acc_last=val_acc,
                     test_acc_best=best['acc'], best_epoch=best['epoch'],
                     note='test_acc_best is selected on the test set (DepGraph-style); report test_acc_last',
                     flops_frac=cost.flops(widths) / F0, params_frac=cost.params(widths) / P0,
                     speedup=F0 / cost.flops(widths),
                     tp_macs=tpF, tp_params=tpP, tp_macs_full=tp_F0, tp_params_full=tp_P0,
                     tp_speedup=(tp_F0 / tpF) if tpF else None,
                     widths=widths, widths_full=full_widths,
                     pruner=pruner.summary() if pruner else None,
                     L_drain=sch.L, t_const_end=sch.t_const_end, total_steps=sch.total,
                     table=a.table, pair=a.pair,
                     train_seconds=train_seconds, gpu_hours=train_seconds * world / 3600, world_size=world,
                     gpu=torch.cuda.get_device_name(dev) if torch.cuda.is_available() else 'cpu',
                     wall_time_this_session=time.time() - tic, args=vars(a))
        with open(os.path.join(run_dir, 'final.json'), 'w') as f:
            json.dump(final, f, indent=1)
        atomic_save(dict(arch=a.arch, dataset=a.dataset, widths=widths, state_dict=model.state_dict()),
                    os.path.join(run_dir, 'final_model.pt'))
        print('FINAL ' + json.dumps({k: v for k, v in final.items() if k != 'args'}), flush=True)
        if hub:
            hub.push(force=True, blocking=True, message=f'{a.run_name}: final')
    if world > 1:
        dist.destroy_process_group()


def load_pruned(path, map_location='cpu'):
    """Rebuild a pruned network from final_model.pt."""
    ck = torch.load(path, map_location=map_location)
    model = build_model(ck['arch'], ck['dataset'], pretrained=False)
    resize_to_widths(model, model.prunable_units(), ck['widths'])
    model.load_state_dict(ck['state_dict'])
    return model


if __name__ == '__main__':
    main()
