"""Build the two comparison tables (markdown) from
  * ND-SFW runs           : <runs>/*/final.json            (written by ndsfw.train; carry `table` and `pair`)
  * reproduced baselines  : bench/results/*.json           (parse_depgraph.py / parse_resrep.py / make_result.py)
  * same-GPU latency      : bench/results/latency/*.json   (latency.py, name = <pair_id>__<method>_s<seed>)
  * reported numbers      : bench/reported.yaml
Rows of a protocol-matched pair share a `pair_id` (= config file stem). Accuracies are test_acc_last, mean ± std
over seeds; best-epoch accuracies (selected on test) are shown separately and marked with †.

python bench/collect.py --runs runs [more_run_dirs ...] --out bench/TABLES.md
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
TITLES = {'table1_scratch': 'Table 1 - pruning during training from scratch',
          'table2_pretrained': 'Table 2 - pruning from a pretrained model'}


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return '-'
    if len(v) == 1:
        return f'{v[0]:.2f} (n=1)'
    return f'{st.mean(v):.2f} ± {st.stdev(v):.2f} (n={len(v)})'


def mean(v, fmt='{:.2f}'):
    v = [x for x in v if x is not None]
    return fmt.format(st.mean(v)) if v else '-'


def macs_str(v):
    v = [x for x in v if x]
    if not v:
        return '-'
    m = st.mean(v)
    return f'{m / 1e9:.3f} G' if m >= 1e9 else f'{m / 1e6:.2f} M'


def load_rows(run_dirs):
    rows = []
    for d in run_dirs:
        for f in glob.glob(os.path.join(d, '*', 'final.json')):
            r = json.load(open(f))
            if not r.get('table'):
                continue
            seed = r['args']['seed']
            rows.append(dict(method='ND-SFW' if r['args']['method'] == 'ndsfw' else 'dense (ours)',
                             pair_id=re.sub(r'_s\d+$', '', r['run']), table=r['table'], seed=seed,
                             source='ours', test_acc_last=r['test_acc_last'], test_acc_best=r['test_acc_best'],
                             tp_macs=r.get('tp_macs'), tp_macs_full=r.get('tp_macs_full'),
                             tp_params=r.get('tp_params'), gpu_hours=r.get('gpu_hours'), gpu=r.get('gpu'),
                             base_acc=None))
    for f in glob.glob(os.path.join(HERE, 'results', '*.json')):
        rows.append(json.load(open(f)))
    rows = [r for r in rows if 'DEBUG' not in r['pair_id']]      # smoke tests never enter the tables
    lat = {}
    for f in glob.glob(os.path.join(HERE, 'results', 'latency', '*.json')):
        r = json.load(open(f))
        lat[r['name']] = r
    for r in rows:
        r['latency'] = lat.get(f"{r['pair_id']}__{r['method']}_s{r['seed']}")
    return rows


def table_md(rows, table):
    out = [f'## {TITLES.get(table, table)}', '',
           '| setting (pair) | method | source | start acc | **acc (last)** | acc best† | MACs | MACs ↓ | '
           'params | GPU-h | latency b1 / b64 (ms) | GPU |',
           '|---|---|---|---|---|---|---|---|---|---|---|---|']
    groups = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['table'] == table:
            groups[r['pair_id']][r['method']].append(r)
    for pid in sorted(groups):
        base = [r.get('base_acc') for m in groups[pid].values() for r in m if r.get('base_acc')]
        for meth in sorted(groups[pid], key=lambda m: (m == 'ND-SFW', m)):
            rs = groups[pid][meth]
            red = [100 * (1 - r['tp_macs'] / r['tp_macs_full']) for r in rs if r.get('tp_macs') and r.get('tp_macs_full')]
            lat = [r['latency'] for r in rs if r.get('latency')]
            lat_s = (f"{mean([l['latency_ms']['1'] for l in lat])} / {mean([l['latency_ms'].get('64') for l in lat])}"
                     if lat else '-')
            out.append(f"| {pid} | {meth} | {rs[0]['source']} | {mean(base) if base else '-'} | "
                       f"**{ms([r['test_acc_last'] for r in rs])}** | {mean([r.get('test_acc_best') for r in rs])} | "
                       f"{macs_str([r.get('tp_macs') for r in rs])} | {mean(red, '{:.1f}%')} | "
                       f"{macs_str([r.get('tp_params') for r in rs]).replace(' G', ' G').replace(' M', ' M')} | "
                       f"{mean([r.get('gpu_hours') for r in rs], '{:.1f}')} | {lat_s} | "
                       f"{', '.join(sorted({r.get('gpu') or '?' for r in rs}))} |")
    return out


def reported_md(rep, table_of_setting):
    out = ['', '### Reported numbers (not reproduced)', '',
           '| setting | method | venue | base acc | acc | reduction / MACs | source | protocol mismatch | verified |',
           '|---|---|---|---|---|---|---|---|---|']
    for r in sorted(rep, key=lambda r: (r['setting'], r['method'])):
        red = (f"{r['flops_reduction']}% ↓" if r.get('flops_reduction') else
               f"{r['flops_retained']}% retained" if r.get('flops_retained') else
               f"{r['macs_g']} G" if r.get('macs_g') else '-')
        acc = f"{r['acc']}" + (f" ± {r['acc_std']}" if r.get('acc_std') else '')
        out.append(f"| {r['setting']} | {r['method']} | {r['venue']} | {r.get('base_acc') or '-'} | {acc} | {red} | "
                   f"{r['source']} | {r.get('protocol_mismatch', '')} | {'yes' if r.get('verified') else '**no**'} |")
    return out


def main():
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', default=['runs'])
    ap.add_argument('--out', default=os.path.join(HERE, 'TABLES.md'))
    a = ap.parse_args()
    rows = load_rows(a.runs)
    rep = yaml.safe_load(open(os.path.join(HERE, 'reported.yaml')))
    md = ['# Results', '', 'Generated by `bench/collect.py`. acc = test accuracy of the final model (mean ± std over '
          'seeds). † best epoch selected on the test set (optimistic, shown for reference only). MACs/params counted '
          'with Torch-Pruning for every row. See `bench/FAIRNESS.md`.', '']
    for t in ('table1_scratch', 'table2_pretrained'):
        md += table_md(rows, t) + ['']
    md += reported_md(rep, None)
    open(a.out, 'w', encoding='utf-8').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
