"""Materialise ImageNet-1k from the Hugging Face Hub (gated dataset `ILSVRC/imagenet-1k`; accept its terms and
`huggingface-cli login` first) into an ImageFolder layout:  <out>/{train,val}/<class_idx:04d>/<n>.JPEG

Shards are downloaded and deleted one at a time, so peak disk use is ~ final size + one shard.
Usage: python scripts/prepare_imagenet_hf.py --out /content/imagenet [--splits train val]
"""
import argparse
import os

from huggingface_hub import HfApi, hf_hub_download

REPO = 'ILSVRC/imagenet-1k'


def write_shard(path, out_dir, prefix):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=['image', 'label'])
    imgs, labels = t.column('image').to_pylist(), t.column('label').to_pylist()
    for i, (im, lab) in enumerate(zip(imgs, labels)):
        d = os.path.join(out_dir, f'{lab:04d}')
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, f'{prefix}_{i:06d}.JPEG'), 'wb') as f:
            f.write(im['bytes'])
    return len(imgs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--splits', nargs='+', default=['train', 'val'])
    ap.add_argument('--tmp', default=None)
    a = ap.parse_args()
    files = HfApi().list_repo_files(REPO, repo_type='dataset')
    for split in a.splits:
        src = 'validation' if split == 'val' else 'train'
        shards = sorted(f for f in files if f.endswith('.parquet') and f'/{src}-' in f)
        assert shards, f'no parquet shards found for {src} in {REPO}'
        out_dir = os.path.join(a.out, split)
        done_flag = os.path.join(out_dir, '.done')
        if os.path.exists(done_flag):
            print(f'{split}: already prepared'); continue
        n = 0
        for k, sh in enumerate(shards):
            mark = os.path.join(out_dir, f'.shard{k:05d}')
            if os.path.exists(mark):
                continue
            p = hf_hub_download(REPO, sh, repo_type='dataset', cache_dir=a.tmp)
            n += write_shard(p, out_dir, f's{k:05d}')
            os.remove(os.path.realpath(p))
            open(mark, 'w').close()
            print(f'{split}: shard {k + 1}/{len(shards)}  images so far (this session) {n}', flush=True)
        open(done_flag, 'w').close()


if __name__ == '__main__':
    main()
