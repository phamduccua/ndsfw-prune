import json
import os

RESULTS = os.path.join(os.path.dirname(__file__), 'results')


def save_result(rec):
    """Baseline result record -> bench/results/<pair_id>_s<seed>.json"""
    need = ['method', 'pair_id', 'table', 'seed', 'test_acc_last', 'source']
    miss = [k for k in need if rec.get(k) is None]
    assert not miss, f'missing fields {miss}'
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, f"{rec['pair_id']}__{rec['method']}_s{rec['seed']}.json")
    with open(path, 'w') as f:
        json.dump(rec, f, indent=1)
    print('wrote', path)
    return path


def active_hours(timestamps, max_gap_s=1800):
    """Sum of gaps between consecutive log timestamps, ignoring gaps > max_gap_s (machine idle / stopped)."""
    h = 0.0
    for t0, t1 in zip(timestamps, timestamps[1:]):
        d = (t1 - t0).total_seconds()
        if d < 0:
            d += 365 * 86400          # year wrap of DepGraph's mm/dd timestamps
        if d <= max_gap_s:
            h += d / 3600
    return h
