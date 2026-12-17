#!/usr/bin/env bash
# Multi-GPU (DDP) single run, e.g. ImageNet ResNet-50 on 4-8 x RTX 3090:
#   NGPU=8 bash scripts/train_ddp.sh configs/table2_pretrained/halp_in_r50_55.yaml --seed 0 --data_root /data/imagenet
# Re-running the same command resumes from runs/<name>/ckpt/latest.pt.
set -eu
cd "$(dirname "$0")/.."
NGPU=${NGPU:-$(nvidia-smi -L | wc -l)}
CFG=$1; shift
torchrun --standalone --nproc_per_node="$NGPU" -m ndsfw.train --config "$CFG" "$@"
