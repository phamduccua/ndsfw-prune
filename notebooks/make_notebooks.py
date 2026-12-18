"""Generate the Colab notebooks (run: python notebooks/make_notebooks.py). Every notebook:
  1. clones/updates this repo and installs requirements,
  2. reads HF_TOKEN from Colab secrets,
  3. runs ONE method for a list of seeds; everything (logs, checkpoints, results) is mirrored to the private HF
     repo, so re-running all cells after a runtime reset resumes where it stopped and skips finished seeds.
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


def md(s):
    return {'cell_type': 'markdown', 'metadata': {}, 'source': s.strip('\n').splitlines(True)}


def code(s):
    return {'cell_type': 'code', 'metadata': {}, 'execution_count': None, 'outputs': [],
            'source': s.strip('\n').splitlines(True)}


SETUP = [
    code('''
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /content | tail -1
'''),
    code('''
import os
if not os.path.exists('/content/ndsfw-prune'):
    !git clone -q {REPO_URL} /content/ndsfw-prune
else:
    !git -C /content/ndsfw-prune pull -q
%cd /content/ndsfw-prune
!pip -q install -r requirements.txt
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')
from huggingface_hub import whoami
print('HF user:', whoami(token=os.environ['HF_TOKEN'])['name'])
'''),
]


FAST_CIFAR = code('''
# CIFAR archives. Order: local file -> cached copy in YOUR private HF repo (seconds) -> cs.toronto.edu with aria2c
# (only the very first time; the original archive is then cached in HF_REPO/data_cache/). torchvision verifies the
# official md5 of the archive in every case, so the data are exactly the official files.
import os, shutil, subprocess
from huggingface_hub import HfApi, hf_hub_download
URLS = {"cifar10": "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz",
        "cifar100": "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"}
D = "/content/data/torchdata"
os.makedirs(D, exist_ok=True)
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo(HF_REPO, private=True, exist_ok=True)
for name in CIFAR:
    arch = URLS[name].rsplit("/", 1)[1]
    f = os.path.join(D, arch)
    if not os.path.exists(f) or os.path.exists(f + ".aria2"):
        try:
            shutil.copy2(hf_hub_download(HF_REPO, f"data_cache/{arch}", token=api.token), f)
            print(f"{name}: copied from {HF_REPO}/data_cache (cached)", flush=True)
        except Exception:
            if subprocess.run("which aria2c", shell=True, capture_output=True).returncode != 0:
                !apt-get -qq install -y aria2 > /dev/null
            print(f"{name}: first download from cs.toronto.edu (aria2c, progress every 10 s; the server is flaky, "
                  f"stalls are retried) ...", flush=True)
            !aria2c -c -x 16 -s 16 -k 1M --file-allocation=none --summary-interval=10 --console-log-level=warn --download-result=hide --timeout=30 --max-tries=0 --retry-wait=5 -d {D} {URLS[name]}
import torchvision
for name in CIFAR:
    cls = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
    cls(D, train=True, download=True); cls(D, train=False, download=True)     # md5-checked
    arch = URLS[name].rsplit("/", 1)[1]
    if not any(x == f"data_cache/{arch}" for x in api.list_repo_files(HF_REPO)):
        api.upload_file(path_or_fileobj=os.path.join(D, arch), path_in_repo=f"data_cache/{arch}", repo_id=HF_REPO)
        print(f"{name}: cached in {HF_REPO}/data_cache/{arch} for the next sessions", flush=True)
print("CIFAR ready:", CIFAR)
''')

PARAMS_COMMON = '''REPO_URL = "https://github.com/<your-github-user>/ndsfw-prune.git"
HF_REPO  = "phamcua/ndsfw-runs"          # private model repo (created automatically)
'''

NOTEBOOKS = {
    '01_ndsfw.ipynb': dict(
        title='ND-SFW (ours): all configs of both tables',
        intro='Runs `ndsfw.train` for each (config, seed). Configs: `configs/table1_scratch/*`, '
              '`configs/table2_pretrained/*`. Paired baselines must use the same seeds.',
        params=PARAMS_COMMON + '''CONFIGS  = ["configs/table2_pretrained/depgraph_c10_r56_2.11x.yaml",
            "configs/table2_pretrained/depgraph_c10_r56_2.55x.yaml"]
SEEDS    = [0, 1, 2]
EXTRA    = "--on_mismatch overwrite"            # replace runs made by an older method version; resume identical ones
IMAGENET_DIR = "/content/imagenet"
''',
        imagenet='any("_in_" in c for c in CONFIGS)',
        cifar='import yaml\nCIFAR = sorted({yaml.safe_load(open(c))["dataset"] for c in CONFIGS} - {"imagenet"})',
        run='''
import yaml
from huggingface_hub import hf_hub_download
for cfg in CONFIGS:
    c = yaml.safe_load(open(cfg))
    data = f"--data_root {IMAGENET_DIR}" if c["dataset"] == "imagenet" else "--data_root /content/data/torchdata"
    for s in SEEDS:
        init = ""
        if c.get("pair") == "resrep":   # start from the base model trained by ResRep with the SAME seed
            init = "--init_ckpt " + hf_hub_download(HF_REPO, f"baselines/resrep/resrep_c10_r56_2.12x_s{s}/src56_train/finish.hdf5",
                                                    token=os.environ["HF_TOKEN"])
        print(f"===== {cfg}  seed {s}")
        !python -u -m ndsfw.train --config {cfg} --seed {s} --hub_repo {HF_REPO} --out_dir /content/runs {data} {init} {EXTRA}
'''),
    '02_depgraph.ipynb': dict(
        title='DepGraph (CVPR 2023): official Torch-Pruning code',
        intro='Settings: `c10_r56_2.11x`, `c10_r56_2.55x`, `c100_vgg19_8.84x`. About 200 epochs of ResNet-56 per run.',
        params=PARAMS_COMMON + '''SETTINGS = ["c10_r56_2.11x", "c10_r56_2.55x"]
SEEDS    = [0, 1, 2]
''',
        cifar='CIFAR = sorted({"cifar100" if s.startswith("c100") else "cifar10" for s in SETTINGS})',
        run='''
for st in SETTINGS:
    for s in SEEDS:
        print(f"===== DepGraph {st} seed {s}")
        !python -u -m bench.runners.depgraph --setting {st} --seed {s} --data_root /content/data --work /content/work --hub_repo {HF_REPO}
'''),
    '03_resrep.ipynb': dict(
        title='ResRep (ICCV 2021): official code (base model 240 ep + ResRep 480 ep)',
        intro='Each seed trains its own base model first (needed: the ND-SFW pair starts from it). '
              'After a seed is done, its base model is at `baselines/resrep/resrep_c10_r56_2.12x_s<seed>/src56_train/'
              'finish.hdf5` in the HF repo; pass it to the ND-SFW pair with `--init_ckpt`.',
        params=PARAMS_COMMON + '''SEEDS = [0, 1, 2]
''',
        cifar='CIFAR = ["cifar10"]',
        run='''
for s in SEEDS:
    print(f"===== ResRep seed {s}")
    !python -u -m bench.runners.resrep --seed {s} --data_root /content/data --work /content/work --hub_repo {HF_REPO}
'''),
    '04_ato_imagenet.ipynb': dict(
        title='ATO (CVPR 2024): official code, ResNet-50 / ImageNet from scratch (Table 1)',
        intro='245 epochs at global batch 1024 (DataParallel over all GPUs). **Very long**: expect many Colab '
              'sessions; the per-epoch resume patch makes that possible. A single 40 GB A100 is probably not '
              'enough memory for batch 1024 in fp32.',
        params=PARAMS_COMMON + '''SETTINGS = ["in_r50_55.2"]
SEEDS    = [0]
IMAGENET_DIR = "/content/imagenet"
''',
        imagenet='True',
        run='''
for st in SETTINGS:
    for s in SEEDS:
        !python -u -m bench.runners.ato --setting {st} --seed {s} --data_root {IMAGENET_DIR} --work /content/work --hub_repo {HF_REPO}
'''),
    '05_halp_imagenet.ipynb': dict(
        title='HALP (NeurIPS 2022): official code, ResNet-50 / ImageNet (Table 2)',
        intro='90 epochs, global batch 1024 without gradient accumulation (see bench/runners/halp.py). '
              'Needs two files from the authors\' Google Drive that Drive refuses to serve to scripts: download '
              '`resnet50_full.pth` and `rn50_titanv_cudnn_batch256.pkl` in a browser and upload them once to your HF '
              'repo under `halp_assets/` (the runner fetches them from there).',
        params=PARAMS_COMMON + '''SETTINGS = ["in_r50_55"]
SEEDS    = [0]
IMAGENET_DIR = "/content/imagenet"
''',
        imagenet='True',
        run='''
for st in SETTINGS:
    for s in SEEDS:
        !python -u -m bench.runners.halp --setting {st} --seed {s} --data_root {IMAGENET_DIR} --work /content/work --hub_repo {HF_REPO}
'''),
}


def build(name, d):
    cells = [md(f'# {d["title"]}\n\n{d["intro"]}\n\n**Setup once:** Colab → Secrets → `HF_TOKEN` (write access); '
                'Runtime → A100 GPU. **After a disconnect:** re-run all cells (finished seeds are skipped, '
                'interrupted ones resume from the Hugging Face copy).'),
             code('# ======================= edit here =======================\n' + d['params'] +
                  '# =========================================================')] + SETUP
    if d.get('cifar'):
        fc = dict(FAST_CIFAR)
        fc['source'] = [d['cifar'] + '\n'] + FAST_CIFAR['source']
        cells.append(fc)
    if d.get('imagenet'):
        cells.append(code('# ImageNet-1k -> local ImageFolder (gated HF dataset ILSVRC/imagenet-1k must be accepted; '
                          '~150 GB disk; resumable)\n'
                          f'if {d["imagenet"]}:\n'
                          '    !python scripts/prepare_imagenet_hf.py --out {IMAGENET_DIR} --tmp /content/hf_tmp'))
    cells.append(code(d['run']))
    return cells


TABLES = [
    md('# Build the comparison tables from everything stored in the HF repo\n\n'
       'Downloads every `*/final.json` (ND-SFW), `bench_results/*.json` (baselines) and `bench_latency/*.json`, then '
       'runs `bench/collect.py`.'),
    code('# ======================= edit here =======================\n' + PARAMS_COMMON +
         '# ========================================================='),
] + SETUP + [
    code('''
from huggingface_hub import snapshot_download
local = snapshot_download(HF_REPO, allow_patterns=["*/final.json", "bench_results/*", "bench_latency/*"],
                          local_dir="/content/hub_results", token=os.environ["HF_TOKEN"])
!mkdir -p bench/results/latency
!cp -n /content/hub_results/bench_results/*.json bench/results/ 2>/dev/null; cp -n /content/hub_results/bench_latency/*.json bench/results/latency/ 2>/dev/null; true
!python bench/collect.py --runs /content/hub_results --out /content/TABLES.md
'''),
    code('''
from IPython.display import Markdown, display
display(Markdown(open("/content/TABLES.md").read()))
'''),
    code('''
# hyper-parameter selection runs (configs/tuning): VALIDATION accuracy only
!python bench/tuning_summary.py --runs /content/hub_results
'''),
]


def write(name, cells):
    nb = {'cells': cells, 'metadata': {'accelerator': 'GPU', 'colab': {'gpuType': 'A100', 'provenance': []},
                                       'kernelspec': {'display_name': 'Python 3', 'name': 'python3'},
                                       'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 0}
    with open(os.path.join(HERE, name), 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print('wrote', name)


if __name__ == '__main__':
    for n, d in NOTEBOOKS.items():
        write(n, build(n, d))
    write('10_tables.ipynb', TABLES)
