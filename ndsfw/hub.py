"""Hugging Face Hub synchronisation of a run directory (for Colab: survive runtime resets).

Layout in the (private) model repo `repo_id`:
    <run_name>/config.yaml, metrics.jsonl, final.json, final_model.pt, ckpt/latest.pt
Uploads run in a background thread; at most one upload is in flight (a new request while one is running is
skipped; the next periodic push or the final blocking push will carry the newest files).
"""
import os
import time


class HubSync:
    def __init__(self, repo_id, run_name, run_dir, token=None, every_min=30.0, squash_every=20):
        from huggingface_hub import HfApi
        self.api = HfApi(token=token or os.environ.get('HF_TOKEN'))
        self.repo_id, self.run_name, self.run_dir = repo_id, run_name, run_dir
        self.every = every_min * 60
        self.last = 0.0
        self.future = None
        self.n_push = 0
        self.squash_every = squash_every
        self.api.create_repo(repo_id, private=True, exist_ok=True, repo_type='model')

    def pull(self):
        """Download <run_name>/* into run_dir's parent. Returns True if a checkpoint was found."""
        from huggingface_hub import snapshot_download
        files = [f for f in self.api.list_repo_files(self.repo_id) if f.startswith(self.run_name + '/')]
        if not files:
            return False
        snapshot_download(self.repo_id, allow_patterns=[f'{self.run_name}/*', f'{self.run_name}/**'],
                          local_dir=os.path.dirname(os.path.abspath(self.run_dir)), token=self.api.token)
        return os.path.exists(os.path.join(self.run_dir, 'ckpt', 'latest.pt'))

    def delete_remote(self):
        """Delete <run_name>/ from the Hub repo (used by --overwrite 1)."""
        files = [f for f in self.api.list_repo_files(self.repo_id) if f.startswith(self.run_name + '/')]
        if files:
            self.api.delete_folder(path_in_repo=self.run_name, repo_id=self.repo_id,
                                   commit_message=f'{self.run_name}: overwrite (delete previous run)')
            print(f'# hub: deleted {self.repo_id}/{self.run_name} ({len(files)} files)', flush=True)

    def push(self, force=False, blocking=False, message=None):
        now = time.time()
        if not force and now - self.last < self.every:
            return
        if self.future is not None and not self.future.done():
            if not blocking:
                return
            self.future.result()
        self.last = now
        self.n_push += 1
        kw = dict(repo_id=self.repo_id, folder_path=self.run_dir, path_in_repo=self.run_name,
                  commit_message=message or f'{self.run_name}: sync {time.strftime("%Y-%m-%d %H:%M:%S")}',
                  ignore_patterns=['*.tmp', '__pycache__/*'])
        if blocking:
            self.api.upload_folder(**kw)
        else:
            self.future = self.api.upload_folder(run_as_future=True, **kw)
        # keep the repo from growing without bound (every push of ckpt/latest.pt adds an LFS version)
        if self.squash_every and self.n_push % self.squash_every == 0:
            try:
                if self.future is not None:
                    self.future.result()
                self.api.super_squash_history(repo_id=self.repo_id)
            except Exception as e:  # squashing is best-effort
                print(f'# hub: super_squash_history failed: {e}', flush=True)

    def wait(self):
        if self.future is not None:
            self.future.result()
