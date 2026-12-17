"""ATO / Auto-Train-Once (CVPR'24) with the official code, ResNet-50 / ImageNet, from scratch. Resumable via the
documented per-epoch save/restore patch (bench/runners/patches.py).

python -m bench.runners.ato --setting in_r50_55.2 --seed 0 --data_root /data/imagenet [--hub_repo user/ndsfw-runs]

Protocol = the README command: stage train-gate, 245 epochs, batch 1024 (DataParallel over all visible GPUs),
AdamW lr 1e-3, wd 5e-2, mixup, label smoothing 0.1, gates 2, start_epoch_hyper 25, start_epoch_gl 50, lmd 0,
grad_mul 5, reg_w 4.0. The FLOPs target p is the remaining fraction of PRUNABLE FLOPs, derived exactly as in the
README (total 4.12283 G, prunable 3.63588 G: 71.2% reduction <-> p = 0.193).
Reported accuracy = masked-model accuracy of the final epoch ("Testing masked" block of the official log).
"""
import argparse
import json
import os
import re
import sys

from .common import REPO_ROOT, Hub, checkout, env_with, gpu_name, n_gpus, publish_result, run

TOTAL_G, PRUNABLE_G = 4.12283, 3.63588
SETTINGS = {'in_r50_55.2': 55.2, 'in_r50_61.7': 61.7, 'in_r50_71.0': 71.0, 'in_r50_71.2': 71.2}


def p_for(reduction_pct):
    remaining = TOTAL_G * (1 - reduction_pct / 100)
    return (remaining - (TOTAL_G - PRUNABLE_G)) / PRUNABLE_G


def parse(log_text):
    blocks = log_text.split('Testing masked')
    acc_last = float(re.findall(r'\* Acc@1 ([\d.]+)', blocks[-1])[0]) if len(blocks) > 1 else None
    masked = [float(re.findall(r'\* Acc@1 ([\d.]+)', b)[0]) for b in blocks[1:] if re.search(r'\* Acc@1', b)]
    flops = [float(x) * 1e9 for x in re.findall(r'\+ Number of FLOPs: ([\d.]+)G', log_text)]
    return acc_last, (max(masked) if masked else None), flops


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', required=True, choices=sorted(SETTINGS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--data_root', required=True, help='ImageNet root with train/ and val/ (ImageFolder)')
    ap.add_argument('--workers', type=int, default=16)
    ap.add_argument('--work', default='./work')
    ap.add_argument('--hub_repo', default=None)
    a = ap.parse_args(argv)
    pair = f'ato_{a.setting}'
    work = os.path.abspath(a.work)
    run_dir = os.path.join(work, 'baselines', 'ato', f'{pair}_s{a.seed}')
    os.makedirs(run_dir, exist_ok=True)
    hub = Hub(a.hub_repo, run_dir, f'baselines/ato/{pair}_s{a.seed}', every_min=30)
    hub.pull()
    if os.path.exists(os.path.join(run_dir, 'DONE')):
        print(f'{pair} s{a.seed}: already done'); return
    repo = checkout('AutoTrainOnce', work)
    p = p_for(SETTINGS[a.setting])
    print(f'# ATO {a.setting}: p = {p:.4f} (README check: 71.2% -> {p_for(71.2):.4f}), GPUs = {n_gpus()}', flush=True)
    cmd = [sys.executable, '-u', os.path.join(repo, 'main.py'), '--arch', 'resnet50', '--workers', str(a.workers),
           '--stage', 'train-gate', '--weight-decay', '5e-2', '--mix_up', 'True', '--p', f'{p:.4f}',
           '--batch-size', '1024', '--lr', '1e-3', '--opt_name', 'ADAMW', '--gates', '2', '--epoch', '245',
           '--start_epoch_hyper', '25', '--start_epoch_gl', '50', '--lmd', '0', '--grad_mul', '5', '--reg_w', '4.0',
           '--seed', str(a.seed), os.path.abspath(a.data_root)]
    log = os.path.join(run_dir, 'train.log')
    run(cmd, run_dir, log, env_with([repo]), hub, os.path.join(run_dir, 'timing.json'))

    acc_last, acc_best, flops = parse(open(log, encoding='utf-8', errors='replace').read())
    tm = json.load(open(os.path.join(run_dir, 'timing.json')))
    rec = dict(method='ATO', pair_id=pair, table='table1_scratch', seed=a.seed, source='reproduced-official',
               test_acc_last=acc_last, test_acc_best=acc_best, tp_macs=flops[-1] if flops else None,
               tp_macs_full=TOTAL_G * 1e9, macs_counter='ATO print_flops (conv + 3*C*HW terms), not Torch-Pruning',
               p=p, gpu_hours=tm['seconds'] * n_gpus() / 3600, gpu=gpu_name(), world_size=n_gpus(), logs=[log],
               base_acc=None, note='from scratch; acc = masked model at the last epoch')
    out = os.path.join(REPO_ROOT, 'bench', 'results', f'{pair}__ATO_s{a.seed}.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(rec, open(out, 'w'), indent=1)
    publish_result(out, hub)
    open(os.path.join(run_dir, 'DONE'), 'w').close()
    hub.push(force=True, blocking=True)


if __name__ == '__main__':
    main()
