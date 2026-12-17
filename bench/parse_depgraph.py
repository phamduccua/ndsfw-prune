"""Parse official DepGraph (Torch-Pruning reproduce/main.py) prune logs into a bench result record.

python bench/parse_depgraph.py --pair depgraph_c10_r56_2.11x --seed 0 --logs <sparse-learning log> [<prune+finetune log>]
(One log if sparse learning, pruning and finetuning ran in one process; two if run with --sl-restore.)
"""
import argparse
import re
from datetime import datetime

from common import active_hours, save_result

TS = re.compile(r'^\[(\d\d/\d\d \d\d:\d\d:\d\d)')


def span_hours(lines):
    ts = [datetime.strptime(m.group(1), '%m/%d %H:%M:%S') for m in map(TS.match, lines) if m]
    if len(ts) < 2:
        return 0.0
    return active_hours(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pair', required=True)
    ap.add_argument('--table', default='table2_pretrained')
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--logs', nargs='+', required=True)
    ap.add_argument('--gpu', default='')
    ap.add_argument('--base_acc', type=float, default=None, help='accuracy of the pretrained start model')
    a = ap.parse_args()
    lines, hours = [], 0.0
    for p in a.logs:
        ls = open(p, encoding='utf-8', errors='ignore').read().splitlines()
        hours += span_hours(ls)
        lines += ls
    txt = '\n'.join(lines)
    ft = txt.split('Finetuning...')
    assert len(ft) >= 2, 'no "Finetuning..." found: the run was made without --finetune'
    ft = ft[-1]
    accs = [float(x) for x in re.findall(r'Epoch \d+/\d+, Acc=([\d.]+)', ft)]
    flops = re.findall(r'FLOPs: ([\d.]+) M => ([\d.]+) M', txt)[-1]
    params = re.findall(r'Params: ([\d.]+) M => ([\d.]+) M', txt)[-1]
    save_result(dict(method='DepGraph', pair_id=a.pair, table=a.table, seed=a.seed, source='reproduced-official',
                     test_acc_last=100 * accs[-1], test_acc_best=100 * max(accs), n_finetune_epochs=len(accs),
                     tp_macs=float(flops[1]) * 1e6, tp_macs_full=float(flops[0]) * 1e6,
                     tp_params=float(params[1]) * 1e6, tp_params_full=float(params[0]) * 1e6,
                     base_acc=a.base_acc, gpu_hours=hours, gpu=a.gpu, logs=a.logs))


if __name__ == '__main__':
    main()
