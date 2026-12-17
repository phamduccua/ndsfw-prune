"""Load a baseline's *own* starting checkpoint into our model, so that ND-SFW starts from exactly the same
weights as the baseline it is compared with (protocol-matched pairs, see bench/FAIRNESS.md).

Formats
  state_dict   : a torch state_dict (optionally under 'state_dict'/'model', optionally with 'module.' prefixes)
                 e.g. Torch-Pruning/DepGraph checkpoints, HALP's model_ckpt/resnet50_full.pth
  resrep_hdf5  : ResRep's hdf5 weights of `src56` (SRCNet, ResNet-56 with 1x1-conv projection shortcuts), e.g.
                 ResRep/src56_train/finish.hdf5. Mapped name-by-name onto CifarResNet(56).
"""
import re

import numpy as np
import torch


def _strip(sd):
    for k in ('state_dict', 'model'):
        if isinstance(sd, dict) and k in sd and isinstance(sd[k], dict):
            sd = sd[k]
    return {re.sub(r'^module\.', '', k): v for k, v in sd.items()}


def _resrep_name(k):
    m = re.match(r'^stage1\.conv1\.(conv|bn)\.(.+)$', k)
    if m:
        return ('conv1.' if m.group(1) == 'conv' else 'bn1.') + m.group(2)
    m = re.match(r'^stage(\d)\.projection\.(conv|bn)\.(.+)$', k)
    if m:
        return f'layer{m.group(1)}.0.downsample.{0 if m.group(2) == "conv" else 1}.{m.group(3)}'
    m = re.match(r'^stage(\d)\.block(\d+)\.conv([12])\.(conv|bn)\.(.+)$', k)
    if m:
        s, b, c, kind, rest = m.groups()
        return f'layer{s}.{b}.{"conv" if kind == "conv" else "bn"}{c}.{rest}'
    m = re.match(r'^linear\.(weight|bias)$', k)
    if m:
        return f'fc.{m.group(1)}'
    return None


def load_init(model, path, fmt='state_dict', strict=True):
    if fmt == 'state_dict':
        sd = _strip(torch.load(path, map_location='cpu', weights_only=False))
    elif fmt == 'resrep_hdf5':
        import h5py
        sd = {}
        with h5py.File(path, 'r') as f:
            for k in f.keys():
                n = _resrep_name(k)
                if n is None:
                    raise KeyError(f'unmapped ResRep key {k}')
                v = np.asarray(f[k])
                sd[n] = torch.from_numpy(v.copy()) if v.ndim else torch.tensor(v.item())
        if 'fc.bias' in sd and sd['fc.bias'].dim() == 0:
            raise ValueError('unexpected ResRep tensor shapes')
        for k, v in list(sd.items()):     # num_batches_tracked must be int64
            if k.endswith('num_batches_tracked'):
                sd[k] = v.long().reshape(())
    else:
        raise ValueError(fmt)
    missing, unexpected = model.load_state_dict(sd, strict=strict)
    return missing, unexpected
