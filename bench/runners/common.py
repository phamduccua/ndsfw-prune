"""Shared machinery for running OFFICIAL baseline code reproducibly and resumably.

* checkout(name)       : clone the official repo at the pinned commit into <work>/third_party/<name>, apply the
                         documented compatibility patches (bench/runners/patches.py) and save their diff.
* run(cmd, ...)        : run a command, tee stdout to a log, accumulate wall time in timing.json, and push the run
                         directory to the Hugging Face Hub every `every_min` minutes while it runs.
* Hub layout           : <hub_repo>/baselines/<method>/<run>/...   (logs, checkpoints, outputs)
                         <hub_repo>/bench_results/<pair>__<method>_s<seed>.json, bench_latency/<...>.json
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SHIMS = os.path.join(os.path.dirname(__file__), 'shims')

REPOS = {
    'Torch-Pruning': ('https://github.com/VainF/Torch-Pruning.git', '14600cf'),
    'ResRep': ('https://github.com/DingXiaoH/ResRep.git', 'a3567a1'),
    'AutoTrainOnce': ('https://github.com/xidongwu/AutoTrainOnce.git', 'f0ebc5b'),
    'HALP': ('https://github.com/NVlabs/HALP.git', 'dfee297'),
}


def sh(cmd, cwd=None, check=True):
    print('$', cmd if isinstance(cmd, str) else ' '.join(cmd), flush=True)
    return subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), check=check)


def checkout(name, work):
    from .patches import PATCHES
    url, commit = REPOS[name]
    dst = os.path.join(work, 'third_party', name)
    if not os.path.exists(os.path.join(dst, '.git')):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        sh(['git', 'clone', '-q', url, dst])
    # always start from the pristine official commit, then (re-)apply the current patches; untracked assets
    # (e.g. HALP's model_ckpt/, LUT/) are kept
    sh(['git', 'reset', '-q', '--hard', commit], cwd=dst)
    if name in PATCHES:
        PATCHES[name](dst)
    diff = subprocess.run(['git', 'diff'], cwd=dst, capture_output=True, text=True).stdout
    with open(os.path.join(work, 'third_party', f'{name}.patches.diff'), 'w') as f:
        f.write(diff)
    return dst


def env_with(pythonpath=(), extra=None):
    env = os.environ.copy()
    pp = [SHIMS] + list(pythonpath) + ([env['PYTHONPATH']] if env.get('PYTHONPATH') else [])
    env['PYTHONPATH'] = os.pathsep.join(pp)
    env['PYTHONUNBUFFERED'] = '1'
    if extra:
        env.update(extra)
    return env


class Hub:
    """Thin wrapper around ndsfw.hub.HubSync for an arbitrary directory."""

    def __init__(self, repo_id, run_dir, path_in_repo, every_min=20):
        self.repo_id = repo_id
        self.sync = None
        if repo_id:
            sys.path.insert(0, REPO_ROOT)
            from ndsfw.hub import HubSync
            self.sync = HubSync(repo_id, path_in_repo, run_dir, every_min=every_min, squash_every=0)

    def pull(self):
        if self.sync is None:
            return False
        from huggingface_hub import snapshot_download
        files = [f for f in self.sync.api.list_repo_files(self.repo_id) if f.startswith(self.sync.run_name + '/')]
        if not files:
            return False
        tmp = self.sync.run_dir + '.__pull'
        snapshot_download(self.repo_id, allow_patterns=[f'{self.sync.run_name}/**'], local_dir=tmp,
                          token=self.sync.api.token)
        src = os.path.join(tmp, self.sync.run_name)
        for root, _, fs in os.walk(src):
            for fn in fs:
                rel = os.path.relpath(os.path.join(root, fn), src)
                dst = os.path.join(self.sync.run_dir, rel)
                if not os.path.exists(dst):
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    shutil.copy2(os.path.join(root, fn), dst)
        shutil.rmtree(tmp, ignore_errors=True)
        return True

    def push(self, force=False, blocking=False):
        if self.sync is not None:
            self.sync.push(force=force, blocking=blocking)

    def upload_file(self, local, path_in_repo):
        if self.sync is not None:
            self.sync.api.upload_file(path_or_fileobj=local, path_in_repo=path_in_repo, repo_id=self.repo_id)


def run(cmd, cwd, log_path, env=None, hub=None, timing_path=None):
    """Run `cmd` (list), tee output to log_path (append), push to hub periodically. Raises on failure."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print('$', ' '.join(cmd), f'  (cwd={cwd})', flush=True)
    t0 = time.time()
    stop = threading.Event()

    def pusher():
        while not stop.wait(60):
            if hub is not None:
                try:
                    hub.push()
                except Exception as e:  # never kill the run because of a failed upload
                    print(f'# hub push failed: {e}', flush=True)

    th = threading.Thread(target=pusher, daemon=True)
    th.start()
    with open(log_path, 'a', encoding='utf-8') as log:
        log.write(f'\n##### {time.strftime("%Y-%m-%d %H:%M:%S")} $ {" ".join(cmd)}\n')
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, errors='replace')
        for line in p.stdout:
            sys.stdout.write(line)
            log.write(line)
            log.flush()
        rc = p.wait()
    stop.set()
    if timing_path:
        tm = json.load(open(timing_path)) if os.path.exists(timing_path) else {'seconds': 0.0, 'sessions': []}
        dt = time.time() - t0
        tm['seconds'] += dt
        tm['sessions'].append(dict(cmd=' '.join(cmd), seconds=dt, rc=rc, end=time.strftime('%Y-%m-%d %H:%M:%S')))
        json.dump(tm, open(timing_path, 'w'), indent=1)
    if hub is not None:
        hub.push(force=True)
    if rc != 0:
        raise RuntimeError(f'command failed with exit code {rc}: {" ".join(cmd)}')


def gpu_name():
    try:
        import torch
        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'
    except Exception:
        return '?'


def n_gpus():
    try:
        import torch
        return torch.cuda.device_count()
    except Exception:
        return 0


def publish_result(result_path, hub, latency_path=None):
    """Copy a bench result (and latency) into bench/results/ and upload to <hub>/bench_results/."""
    dst_dir = os.path.join(REPO_ROOT, 'bench', 'results')
    os.makedirs(os.path.join(dst_dir, 'latency'), exist_ok=True)
    if os.path.abspath(os.path.dirname(result_path)) != os.path.abspath(dst_dir):
        shutil.copy2(result_path, dst_dir)
    if hub is not None and hub.sync is not None:
        hub.upload_file(result_path, f'bench_results/{os.path.basename(result_path)}')
        if latency_path and os.path.exists(latency_path):
            hub.upload_file(latency_path, f'bench_latency/{os.path.basename(latency_path)}')
