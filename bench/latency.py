"""Same-GPU latency (and optional MACs) of any final model -> bench/results/latency/<name>.json

ND-SFW      : python bench/latency.py --name ndsfw_depgraph_c10_r56_2.11x_s0 --ndsfw runs/<run>/final_model.pt
pickled net : python bench/latency.py --name depgraph_..._s0 --module <path.pth> --pythonpath <repo dir> --input 32
"""
import argparse
import json
import os
import statistics
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


@torch.no_grad()
def bench(model, size, bs, dev, iters=200, warmup=50):
    x = torch.randn(bs, 3, size, size, device=dev)
    for _ in range(warmup):
        model(x)
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter(); model(x); torch.cuda.synchronize(); ts.append(time.perf_counter() - t0)
    return 1000 * statistics.median(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--ndsfw', default=None)
    ap.add_argument('--module', default=None)
    ap.add_argument('--pythonpath', nargs='*', default=[], help='extra import paths needed to unpickle the module')
    ap.add_argument('--input', type=int, default=None)
    ap.add_argument('--batch', type=int, nargs='+', default=[1, 64])
    a = ap.parse_args()
    dev = 'cuda'
    torch.backends.cudnn.benchmark = True
    if a.ndsfw:
        from ndsfw.train import load_pruned
        from ndsfw.models import INPUT_SIZE
        ck = torch.load(a.ndsfw, map_location='cpu', weights_only=False)
        model, size = load_pruned(a.ndsfw), INPUT_SIZE[ck['dataset']]
    else:
        for pp in a.pythonpath:
            sys.path.insert(0, pp)
        model, size = torch.load(a.module, map_location='cpu', weights_only=False), a.input
    model = model.to(dev).eval()
    rec = dict(name=a.name, gpu=torch.cuda.get_device_name(), torch=torch.__version__, input=size,
               latency_ms={str(b): bench(model, size, b, dev) for b in a.batch})
    try:
        import torch_pruning as tp
        rec['tp_macs'], rec['tp_params'] = map(float, tp.utils.count_ops_and_params(
            model, torch.zeros(1, 3, size, size, device=dev)))
    except ImportError:
        pass
    out = os.path.join(os.path.dirname(__file__), 'results', 'latency', a.name + '.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rec, open(out, 'w'), indent=1)
    print(json.dumps(rec))


if __name__ == '__main__':
    main()
