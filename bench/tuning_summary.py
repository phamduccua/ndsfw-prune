"""Summary of the hyper-parameter selection runs (table: tuning). Shows VALIDATION accuracy only.

python bench/tuning_summary.py --runs runs                # local run dirs
python bench/tuning_summary.py --hub_repo <user>/ndsfw-runs  # or straight from the HF repo
"""
import argparse
import glob
import json
import os
import re
import statistics as st
from collections import defaultdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='*', default=['runs'])
    ap.add_argument('--hub_repo', default=None)
    a = ap.parse_args()
    files = [f for d in a.runs for f in glob.glob(os.path.join(d, '*', 'final.json'))]
    if a.hub_repo:
        from huggingface_hub import snapshot_download
        local = snapshot_download(a.hub_repo, allow_patterns=['*/final.json'], token=os.environ.get('HF_TOKEN'))
        files += glob.glob(os.path.join(local, '*', 'final.json'))
    rows = defaultdict(list)
    for f in files:
        r = json.load(open(f))
        if r.get('table') != 'tuning':
            continue
        rows[re.sub(r'_s\d+$', '', r['run'])].append((r.get('val_acc_last'), r.get('tp_macs')))
    print(f"{'config':50s} {'n':>2s} {'val acc (last)':>18s} {'MACs':>10s}")
    for k in sorted(rows, key=lambda k: -st.mean(v for v, _ in rows[k] if v is not None)):
        v = [x for x, _ in rows[k] if x is not None]
        sd = st.stdev(v) if len(v) > 1 else 0.0
        print(f'{k:50s} {len(v):2d} {st.mean(v):10.2f} ± {sd:5.2f} {rows[k][0][1] / 1e6:9.2f}M')


if __name__ == '__main__':
    main()
