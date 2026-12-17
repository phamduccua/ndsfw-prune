#!/usr/bin/env bash
# Official baselines on a multi-GPU server, one job per GPU (CIFAR methods), resumable and skip-if-done.
#   METHOD=depgraph SETTINGS="c10_r56_2.11x c10_r56_2.55x" SEEDS="0 1 2" GPUS="0 1 2" bash scripts/run_baselines.sh
#   METHOD=resrep   SETTINGS="c10_r56_2.12x" SEEDS="0 1 2" GPUS="3 4 5" bash scripts/run_baselines.sh
# ImageNet baselines use all visible GPUs of one job:
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m bench.runners.halp --setting in_r50_55 --seed 0 --data_root /data/imagenet
#   CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 python -m bench.runners.ato  --setting in_r50_55.2 --seed 0 --data_root /data/imagenet
# Optional mirror to the HF Hub: EXTRA="--hub_repo <hf-user>/ndsfw-runs"
set -u
cd "$(dirname "$0")/.."
METHOD=${METHOD:?set METHOD=depgraph|resrep}
SETTINGS=${SETTINGS:?}
SEEDS=${SEEDS:-0}
GPUS=${GPUS:-0}
DATA=${DATA:-./data}
WORK=${WORK:-./work}
EXTRA=${EXTRA:-}
mkdir -p "$WORK/_logs"
JOBS=()
for st in $SETTINGS; do for s in $SEEDS; do JOBS+=("$st|$s"); done; done
read -r -a G <<< "$GPUS"
worker() {
  local gpu=$1 w=$2 nw=$3 i=0
  for job in "${JOBS[@]}"; do
    if (( i % nw == w )); then
      local st=${job%|*} s=${job#*|}
      echo "[gpu $gpu] $METHOD $st s$s start $(date)"
      CUDA_VISIBLE_DEVICES=$gpu python -u -m bench.runners.$METHOD --setting "$st" --seed "$s" --data_root "$DATA" \
        --work "$WORK" $EXTRA > "$WORK/_logs/${METHOD}_${st}_s${s}.log" 2>&1
      echo "[gpu $gpu] $METHOD $st s$s end rc=$? $(date)"
    fi
    i=$((i + 1))
  done
}
for k in "${!G[@]}"; do worker "${G[$k]}" "$k" "${#G[@]}" & done
wait
