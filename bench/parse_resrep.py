"""ResRep (official code) -> bench result record.

Re-evaluates ResRep's final pruned weights with OUR evaluation code: the pruned hdf5 is mapped onto
CifarResNet(56) with the inferred internal widths, then it is evaluated on the CIFAR-10 test set and its MACs
are counted with Torch-Pruning. This is the same counter used for every other row.
python bench/parse_resrep.py --seed 0 --hdf5 ResRep/resrep_models/src56_train/finish_converted.hdf5 \
       --logs ResRep/resrep_models/src56_train/log.txt --data_root <cifar root>
"""
import argparse
import os
import re
import sys
from datetime import datetime

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import active_hours, save_result                                   # noqa: E402
from ndsfw.convert import load_init                              # noqa: E402
from ndsfw.models import build_model                             # noqa: E402
from ndsfw.surgery import resize_to_widths                       # noqa: E402

TS = re.compile(r'^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)')


def resrep_widths(path):
    import h5py
    with h5py.File(path, 'r') as f:
        return [f[f'stage{s}.block{b}.conv1.conv.weight'].shape[0] for s in (1, 2, 3) for b in range(9)]


@torch.no_grad()
def cifar10_test_acc(model, root, mean, std, dev):
    import torchvision
    te = torchvision.datasets.CIFAR10(root, train=False, download=True)
    X = torch.from_numpy(te.data).permute(0, 3, 1, 2).float().div(255).to(dev)
    Y = torch.tensor(te.targets, device=dev)
    X = (X - torch.tensor(mean, device=dev).view(1, 3, 1, 1)) / torch.tensor(std, device=dev).view(1, 3, 1, 1)
    model.eval()
    return sum((model(X[i:i + 500]).argmax(1) == Y[i:i + 500]).sum().item() for i in range(0, len(X), 500)) / 100


def log_hours(paths):
    h = 0.0
    for p in paths:
        ts = [datetime.strptime(m.group(1), '%Y-%m-%d %H:%M:%S')
              for m in map(TS.match, open(p, encoding='utf-8', errors='ignore')) if m]
        h += active_hours(ts)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', default='resrep_c10_r56_2.12x')
    ap.add_argument('--table', default='table2_pretrained')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--hdf5', required=True, help='pruned (converted) weights written by ResRep')
    ap.add_argument('--logs', nargs='*', default=[], help='log.txt of the ResRep PRUNING phase (val curve, GPU time)')
    ap.add_argument('--pretrain_logs', nargs='*', default=[], help='log.txt of the base-model training (cost only)')
    ap.add_argument('--save_model', default=None, help='write the pruned net in ndsfw final_model.pt format')
    ap.add_argument('--data_root', required=True)
    ap.add_argument('--gpu', default='')
    ap.add_argument('--base_acc', type=float, default=None)
    a = ap.parse_args()
    import torch_pruning as tp
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    m = build_model('resnet56', 'cifar10')
    full = tp.utils.count_ops_and_params(m.eval(), torch.zeros(1, 3, 32, 32))
    resize_to_widths(m, m.prunable_units(), resrep_widths(a.hdf5))
    load_init(m, a.hdf5, 'resrep_hdf5')
    macs, params = tp.utils.count_ops_and_params(m.eval(), torch.zeros(1, 3, 32, 32))
    acc = cifar10_test_acc(m.to(dev), a.data_root, (0.5,) * 3, (0.5,) * 3, dev)
    if a.save_model:
        torch.save(dict(arch='resnet56', dataset='cifar10', widths=resrep_widths(a.hdf5),
                        state_dict={k: v.cpu() for k, v in m.state_dict().items()}), a.save_model)
    vals = []
    for p in a.logs:
        vals += [float(x) for x in re.findall(r'val at epoch \d+, top1=([\d.]+)', open(p, errors='ignore').read())]
    save_result(dict(method='ResRep', pair_id=a.pair, table=a.table, seed=a.seed, source='reproduced-official',
                     test_acc_last=acc, test_acc_best=max(vals) if vals else None,
                     tp_macs=float(macs), tp_macs_full=float(full[0]), tp_params=float(params),
                     tp_params_full=float(full[1]), widths=resrep_widths(a.hdf5), base_acc=a.base_acc,
                     gpu_hours=log_hours(a.logs), pretrain_gpu_hours=log_hours(a.pretrain_logs) or None,
                     gpu=a.gpu, hdf5=a.hdf5, logs=a.logs,
                     note='test_acc_last re-evaluated by bench (fp32, ResRep normalisation 0.5/0.5)'))


if __name__ == '__main__':
    main()
