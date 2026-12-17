"""DepGraph (CVPR'23) with the official Torch-Pruning `reproduce/main.py`, resumable.

python -m bench.runners.depgraph --setting c10_r56_2.11x --seed 0 --data_root ./data [--hub_repo user/ndsfw-runs]

Protocol (official logs / reproduce/readme.md): group_sl, global pruning, reg 5e-4, batch 128, 100 ep sparse learning
+ 100 ep finetune (lr 0.01, x0.1 at 60/80). readme.md omits --finetune although the official logs finetune -> we
pass it. Resume granularity: if the process dies after sparse learning, the saved sparse model is re-used
(--sl-restore) and pruning+finetuning restart; a death during sparse learning restarts it (official code has no
mid-phase checkpoints). main.py has no seed flag: different seeds = independent runs with torch's default RNG.
"""
import argparse
import glob
import os
import subprocess
import sys
import urllib.request

from .common import REPO_ROOT, SHIMS, Hub, checkout, env_with, gpu_name, publish_result, run

REL = 'https://github.com/VainF/Torch-Pruning/releases/download/v1.1.4/'
SETTINGS = {
    'c10_r56_2.11x': dict(dataset='cifar10', model='resnet56', speed_up=2.11, ckpt='cifar10_resnet56.pth', base=93.53),
    'c10_r56_2.55x': dict(dataset='cifar10', model='resnet56', speed_up=2.55, ckpt='cifar10_resnet56.pth', base=93.53),
    'c100_vgg19_8.84x': dict(dataset='cifar100', model='vgg19', speed_up=8.84, ckpt='cifar100_vgg19.pth', base=73.50),
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', required=True, choices=sorted(SETTINGS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--data_root', default='./data', help='CIFAR is downloaded to <data_root>/torchdata')
    ap.add_argument('--work', default='./work')
    ap.add_argument('--hub_repo', default=None)
    ap.add_argument('--debug_epochs', type=int, default=0, help='smoke test only: shorten both phases (not a result)')
    a = ap.parse_args(argv)
    S = SETTINGS[a.setting]
    pair = f'depgraph_{a.setting}' + ('_DEBUG' if a.debug_epochs else '')
    work, data_root = os.path.abspath(a.work), os.path.abspath(a.data_root)
    run_dir = os.path.join(work, 'baselines', 'depgraph', f'{pair}_s{a.seed}')
    out = os.path.join(run_dir, 'out')
    os.makedirs(out, exist_ok=True)
    hub = Hub(a.hub_repo, run_dir, f'baselines/depgraph/{pair}_s{a.seed}')
    hub.pull()
    if os.path.exists(os.path.join(run_dir, 'DONE')):
        print(f'{pair} s{a.seed}: already done'); return

    repo = checkout('Torch-Pruning', work)
    rep = os.path.join(repo, 'reproduce')
    ck = os.path.join(rep, 'pretrained', S['ckpt'])
    if not os.path.exists(ck):
        os.makedirs(os.path.dirname(ck), exist_ok=True)
        urllib.request.urlretrieve(REL + S['ckpt'], ck)

    cmd = [sys.executable, '-u', 'main.py', '--mode', 'prune', '--model', S['model'], '--batch-size', '128',
           '--restore', ck, '--dataset', S['dataset'], '--method', 'group_sl', '--speed-up', str(S['speed_up']),
           '--global-pruning', '--reg', '5e-4', '--dataroot', data_root, '--output-dir', out, '--finetune']
    if a.debug_epochs:
        cmd += ['--sl-total-epochs', str(a.debug_epochs), '--total-epochs', str(a.debug_epochs)]
    sparse = glob.glob(os.path.join(out, '**', 'reg_*.pth'), recursive=True)
    n = len(glob.glob(os.path.join(run_dir, 'stage*.log')))
    if sparse:
        cmd += ['--sl-restore', 'yes']        # sparse learning finished in an earlier session
    run(cmd, rep, os.path.join(run_dir, f'stage{n + 1}.log'), env_with([rep]), hub,
        os.path.join(run_dir, 'timing.json'))

    logs = sorted(glob.glob(os.path.join(run_dir, 'stage*.log')))
    gpu = gpu_name()
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, 'bench', 'parse_depgraph.py'), '--pair', pair,
                    '--seed', str(a.seed), '--gpu', gpu, '--base_acc', str(S['base']), '--logs', *logs],
                   check=True, cwd=os.path.join(REPO_ROOT, 'bench'))
    res = os.path.join(REPO_ROOT, 'bench', 'results', f'{pair}__DepGraph_s{a.seed}.json')
    net = glob.glob(os.path.join(out, '**', f"{S['dataset']}_{S['model']}_group_sl.pth"), recursive=True)
    lat = None
    if net:
        name = f'{pair}__DepGraph_s{a.seed}'
        subprocess.run([sys.executable, os.path.join(REPO_ROOT, 'bench', 'latency.py'), '--name', name,
                        '--module', net[0], '--input', '32', '--pythonpath', SHIMS, rep], check=True)
        lat = os.path.join(REPO_ROOT, 'bench', 'results', 'latency', name + '.json')
    publish_result(res, hub, lat)
    open(os.path.join(run_dir, 'DONE'), 'w').close()
    hub.push(force=True, blocking=True)


if __name__ == '__main__':
    main()
