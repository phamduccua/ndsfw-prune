"""Manual result record for a reproduced baseline whose output format has no parser yet (ATO, HALP).
Prefer re-evaluating the baseline's final model with bench/latency.py --eval where possible.
python bench/make_result.py --method ATO --pair ato_in_r50 --table table1_scratch --seed 0 --acc_last 76.4 \
       --tp_macs 1.85e9 --tp_macs_full 4.12e9 --gpu_hours 900 --gpu "RTX 3090" --log path/to/log
"""
import argparse

from common import save_result

ap = argparse.ArgumentParser()
for k in ('method', 'pair', 'table', 'gpu', 'log', 'note'):
    ap.add_argument(f'--{k}', default='')
ap.add_argument('--seed', type=int, required=True)
for k in ('acc_last', 'acc_best', 'tp_macs', 'tp_macs_full', 'tp_params', 'tp_params_full', 'gpu_hours', 'base_acc'):
    ap.add_argument(f'--{k}', type=float, default=None)
a = ap.parse_args()
save_result(dict(method=a.method, pair_id=a.pair, table=a.table, seed=a.seed, source='reproduced-official',
                 test_acc_last=a.acc_last, test_acc_best=a.acc_best, tp_macs=a.tp_macs, tp_macs_full=a.tp_macs_full,
                 tp_params=a.tp_params, tp_params_full=a.tp_params_full, base_acc=a.base_acc,
                 gpu_hours=a.gpu_hours, gpu=a.gpu, logs=[a.log], note=a.note or 'entered manually'))
