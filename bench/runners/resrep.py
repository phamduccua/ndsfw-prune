"""ResRep (ICCV'21) with the official code, resumable (official `-c continue`).

python -m bench.runners.resrep --seed 0 --data_root ./data [--hub_repo user/ndsfw-runs]

Protocol (official rr/exp_resrep.py, src56): base model 240 ep (train_base_model.py), then ResRep 480 ep,
batch 64, cosine lr 0.01, wd 1e-4, lasso 1e-4, flops_target 0.471. Each seed runs in its own directory (the official
scripts write to relative paths). The final pruned model (finish_converted.hdf5) is re-evaluated by
bench/parse_resrep.py with the common evaluation code and the Torch-Pruning MACs counter.
"""
import argparse
import os
import subprocess
import sys

from .common import REPO_ROOT, Hub, checkout, env_with, gpu_name, publish_result, run


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', default='c10_r56_2.12x', choices=['c10_r56_2.12x'])
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--data_root', default='./data')
    ap.add_argument('--work', default='./work')
    ap.add_argument('--hub_repo', default=None)
    a = ap.parse_args(argv)
    pair = f'resrep_{a.setting}'
    work, data_root = os.path.abspath(a.work), os.path.abspath(a.data_root)
    run_dir = os.path.join(work, 'baselines', 'resrep', f'{pair}_s{a.seed}')
    os.makedirs(run_dir, exist_ok=True)
    hub = Hub(a.hub_repo, run_dir, f'baselines/resrep/{pair}_s{a.seed}')
    hub.pull()
    if os.path.exists(os.path.join(run_dir, 'DONE')):
        print(f'{pair} s{a.seed}: already done'); return

    repo = checkout('ResRep', work)
    import torchvision
    tdir = os.path.join(data_root, 'torchdata')
    torchvision.datasets.CIFAR10(tdir, train=True, download=True)
    link = os.path.join(run_dir, 'cifar10_data')          # ResRep reads CIFAR from ./cifar10_data (download=False)
    if not os.path.exists(link):
        if os.name == 'nt':
            subprocess.run(['cmd', '/c', 'mklink', '/J', link, tdir], check=True)
        else:
            os.symlink(tdir, link)
    env = env_with([repo], {'CUDA_VISIBLE_DEVICES': os.environ.get('CUDA_VISIBLE_DEVICES', '0')})
    timing = os.path.join(run_dir, 'timing.json')

    base_done = os.path.join(run_dir, 'src56_train', 'finish.hdf5')
    if not os.path.exists(base_done):
        cont = ['-c', 'continue'] if os.path.exists(os.path.join(run_dir, 'src56_train', 'latest.pth')) else []
        run([sys.executable, '-u', os.path.join(repo, 'train_base_model.py'), '-a', 'src56', *cont], run_dir,
            os.path.join(run_dir, 'base.log'), env, hub, timing)
    final = os.path.join(run_dir, 'resrep_models', 'src56_train', 'finish_converted.hdf5')
    if not os.path.exists(final):
        cont = ['-c', 'continue'] if os.path.exists(
            os.path.join(run_dir, 'resrep_models', 'src56_train', 'latest.pth')) else []
        run([sys.executable, '-u', os.path.join(repo, 'rr', 'exp_resrep.py'), '-a', 'src56', *cont], run_dir,
            os.path.join(run_dir, 'prune.log'), env, hub, timing)

    import torch
    sys.path.insert(0, REPO_ROOT)
    from ndsfw.convert import load_init
    from ndsfw.models import build_model
    base_m = build_model('resnet56', 'cifar10')
    load_init(base_m, base_done, 'resrep_hdf5')
    sys.path.insert(0, os.path.join(REPO_ROOT, 'bench'))
    from parse_resrep import cifar10_test_acc
    base_acc = cifar10_test_acc(base_m.to('cuda' if torch.cuda.is_available() else 'cpu'), tdir, (0.5,) * 3,
                                (0.5,) * 3, 'cuda' if torch.cuda.is_available() else 'cpu')
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, 'bench', 'parse_resrep.py'), '--pair', pair,
                    '--seed', str(a.seed), '--hdf5', final, '--data_root', tdir, '--gpu', gpu_name(),
                    '--base_acc', str(base_acc), '--save_model', os.path.join(run_dir, 'pruned_model.pt'),
                    '--logs', os.path.join(run_dir, 'resrep_models', 'src56_train', 'log.txt'),
                    '--pretrain_logs', os.path.join(run_dir, 'src56_train', 'log.txt')],
                   check=True, cwd=os.path.join(REPO_ROOT, 'bench'))
    res = os.path.join(REPO_ROOT, 'bench', 'results', f'{pair}__ResRep_s{a.seed}.json')
    name = f'{pair}__ResRep_s{a.seed}'
    subprocess.run([sys.executable, os.path.join(REPO_ROOT, 'bench', 'latency.py'), '--name', name,
                    '--ndsfw', os.path.join(run_dir, 'pruned_model.pt')], check=True)
    publish_result(res, hub, os.path.join(REPO_ROOT, 'bench', 'results', 'latency', name + '.json'))
    open(os.path.join(run_dir, 'DONE'), 'w').close()
    hub.push(force=True, blocking=True)


if __name__ == '__main__':
    main()
