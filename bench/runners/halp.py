"""HALP (NeurIPS'22) with the official code, ResNet-50 / ImageNet, from HALP's own pretrained model. Runs on
torch 2.x via the documented APEX -> native AMP/DDP patch, resumable per epoch (bench/runners/patches.py).

python -m bench.runners.halp --setting in_r50_55 --seed 0 --data_root /data/imagenet [--hub_repo user/ndsfw-runs]

Protocol = configs/exp_configs/rn50_imagenet_prune.yaml (90 ep, optimizer batch 1024, lr 1.024 warmup 8 + cosine,
momentum 0.875, wd 3.05e-5, LS 0.1, latency target from the TitanV LUT, prune_ratio 0.45 for HALP-55).
IMPORTANT: the official step() zeroes the gradients every micro-batch, so `optimizer_batch_size` > GPUs x batch_size
does NOT accumulate gradients. We therefore always set batch_size = 1024 / n_gpus (no accumulation), i.e. the
global batch is 1024 as on the authors' 8 GPUs; this needs enough GPU memory (e.g. 8 x 24 GB, 4 x 40 GB, 2 x 80 GB).
Assets (HALP Google Drive): model_ckpt/resnet50_full.pth and LUT/rn50_titanv_cudnn_batch256.pkl.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys

import yaml

from .common import REPO_ROOT, Hub, checkout, env_with, gpu_name, n_gpus, publish_result, run

SETTINGS = {'in_r50_80': 0.20, 'in_r50_55': 0.45, 'in_r50_30': 0.70}
DRIVE_CKPT_FOLDER = 'https://drive.google.com/drive/folders/1YebNJp1zjHb2RbeJolfO6yxiWvQSpQmQ'
DRIVE_LUT_FILE = 'https://drive.google.com/file/d/172TcEREnaS7fH_WKw-8pNppRSY_GKTKu/view'

COUNT_SNIPPET = r'''
import sys, json, torch, torch_pruning as tp
from models.create_model import get_model
m = get_model("resnet50", 1000, False, group_mask_file=sys.argv[1]).eval()
macs, params = tp.utils.count_ops_and_params(m, torch.zeros(1, 3, 224, 224))
full = tp.utils.count_ops_and_params(get_model("resnet50", 1000, False).eval(), torch.zeros(1, 3, 224, 224))
torch.save(m, sys.argv[2])
print("BENCH_COUNT " + json.dumps(dict(macs=float(macs), params=float(params), macs_full=float(full[0]), params_full=float(full[1]))))
'''


MANUAL = (f'Download them in a browser (Google Drive usually refuses automated downloads of these files):\n'
          f'  resnet50_full.pth            from {DRIVE_CKPT_FOLDER}\n'
          f'  rn50_titanv_cudnn_batch256.pkl from {DRIVE_LUT_FILE}\n'
          f'put both in one folder (or in your HF repo under halp_assets/) and pass --assets_dir <folder>.')


def assets(repo, assets_dir=None, hub=None):
    import shutil
    ck = os.path.join(repo, 'model_ckpt', 'resnet50_full.pth')
    lut = os.path.join(repo, 'LUT', 'rn50_titanv_cudnn_batch256.pkl')
    for dst in (ck, lut):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if os.path.exists(dst):
            continue
        if assets_dir and os.path.exists(os.path.join(assets_dir, os.path.basename(dst))):
            shutil.copy2(os.path.join(assets_dir, os.path.basename(dst)), dst)
        elif hub is not None and hub.sync is not None:       # optional copy kept in the HF repo
            try:
                from huggingface_hub import hf_hub_download
                shutil.copy2(hf_hub_download(hub.repo_id, f'halp_assets/{os.path.basename(dst)}',
                                             token=hub.sync.api.token), dst)
            except Exception:
                pass
    if not os.path.exists(ck) or not os.path.exists(lut):
        try:
            import gdown
        except ImportError:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'gdown'], check=True)
            import gdown
        if not os.path.exists(ck):
            tmp = os.path.join(repo, '_drive_ckpt')
            try:
                gdown.download_folder(DRIVE_CKPT_FOLDER, output=tmp, quiet=False)
            except Exception as e:
                raise RuntimeError(f'HALP assets missing ({e}).\n' + MANUAL)
            found = glob.glob(os.path.join(tmp, '**', 'resnet50_full.pth'), recursive=True)
            if not found:
                raise RuntimeError('resnet50_full.pth not in the downloaded folder.\n' + MANUAL)
            os.replace(found[0], ck)
        try:
            if not os.path.exists(lut):
                gdown.download(DRIVE_LUT_FILE, lut, quiet=False, fuzzy=True)
        except Exception as e:
            raise RuntimeError(f'HALP assets missing ({e}).\n' + MANUAL)
    if not os.path.exists(ck) or not os.path.exists(lut):
        raise RuntimeError('HALP assets missing.\n' + MANUAL)
    return ck, lut


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--setting', required=True, choices=sorted(SETTINGS))
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--data_root', required=True, help='ImageNet root with train/ and val/ (ImageFolder)')
    ap.add_argument('--workers', type=int, default=8, help='per process')
    ap.add_argument('--work', default='./work')
    ap.add_argument('--hub_repo', default=None)
    ap.add_argument('--assets_dir', default=None, help='folder with resnet50_full.pth + rn50_titanv_cudnn_batch256.pkl')
    a = ap.parse_args(argv)
    pair = f'halp_{a.setting}'
    work = os.path.abspath(a.work)
    run_dir = os.path.join(work, 'baselines', 'halp', f'{pair}_s{a.seed}')
    out = os.path.join(run_dir, 'out')
    os.makedirs(out, exist_ok=True)
    hub = Hub(a.hub_repo, run_dir, f'baselines/halp/{pair}_s{a.seed}', every_min=30)
    hub.pull()
    if os.path.exists(os.path.join(run_dir, 'DONE')):
        print(f'{pair} s{a.seed}: already done'); return
    repo = checkout('HALP', work)
    ck, lut = assets(repo, a.assets_dir, hub)
    ng = max(1, n_gpus())
    assert 1024 % ng == 0, 'number of GPUs must divide 1024'
    cfg = yaml.safe_load(open(os.path.join(repo, 'configs', 'exp_configs', 'rn50_imagenet_prune.yaml')))
    cfg.update(data_root=os.path.abspath(a.data_root), workers=a.workers, batch_size=1024 // ng,
               optimizer_batch_size=1024, prune_ratio=SETTINGS[a.setting], latency_lut_file=lut)
    exp = os.path.join(run_dir, 'exp.yaml')
    yaml.safe_dump(cfg, open(exp, 'w'), sort_keys=False)
    cmd = [sys.executable, 'multiproc.py', '--nproc_per_node', str(ng), '--output_dir', out, 'main.py',
           '--exp', exp, '--pretrained', ck, '--seed', str(a.seed)]
    log = os.path.join(run_dir, 'train.log')
    run(cmd, repo, log, env_with([repo], {'BENCH_RESUME': os.path.join(out, 'bench_resume.pth')}), hub,
        os.path.join(run_dir, 'timing.json'))

    txt = open(log, encoding='utf-8', errors='replace').read()
    vals = [float(x) for x in re.findall(r'Validate ===== loss \S+, top1 ([\d.]+)', txt)]
    arch = os.path.join(run_dir, 'pruned_arch.pth')
    cnt = subprocess.run([sys.executable, '-c', COUNT_SNIPPET, os.path.join(out, 'group_mask.pkl'), arch],
                         cwd=repo, capture_output=True, text=True, env=env_with([repo]))
    c = json.loads(re.findall(r'BENCH_COUNT (.*)', cnt.stdout)[-1]) if 'BENCH_COUNT' in cnt.stdout else {}
    tm = json.load(open(os.path.join(run_dir, 'timing.json')))
    rec = dict(method='HALP', pair_id=pair, table='table2_pretrained', seed=a.seed, source='reproduced-official',
               test_acc_last=vals[-1] if vals else None, test_acc_best=max(vals) if vals else None,
               tp_macs=c.get('macs'), tp_macs_full=c.get('macs_full'), tp_params=c.get('params'),
               tp_params_full=c.get('params_full'), gpu_hours=tm['seconds'] * ng / 3600, gpu=gpu_name(),
               world_size=ng, logs=[log], base_acc=None,
               note='validation log of the last epoch (masked weights); APEX->native AMP patch, see patches.py')
    res = os.path.join(REPO_ROOT, 'bench', 'results', f'{pair}__HALP_s{a.seed}.json')
    os.makedirs(os.path.dirname(res), exist_ok=True)
    json.dump(rec, open(res, 'w'), indent=1)
    lat = None
    if os.path.exists(arch):
        name = f'{pair}__HALP_s{a.seed}'
        subprocess.run([sys.executable, os.path.join(REPO_ROOT, 'bench', 'latency.py'), '--name', name, '--module',
                        arch, '--input', '224', '--pythonpath', repo], check=True)
        lat = os.path.join(REPO_ROOT, 'bench', 'results', 'latency', name + '.json')
    publish_result(res, hub, lat)
    open(os.path.join(run_dir, 'DONE'), 'w').close()
    hub.push(force=True, blocking=True)


if __name__ == '__main__':
    main()
