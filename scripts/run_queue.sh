#!/usr/bin/env bash
# Run a list of (config, seed) jobs on a multi-GPU server (e.g. 4-8 x RTX 3090), one job per GPU.
# Usage:
#   GPUS="0 1 2 3" SEEDS="0 1 2" bash scripts/run_queue.sh configs/table2_pretrained/depgraph_c10_r56_2.11x.yaml configs/table2_pretrained/depgraph_c10_r56_2.55x.yaml
# Extra args for every job:  EXTRA="--hub_repo user/ndsfw-runs" bash scripts/run_queue.sh ...
# Jobs that already have runs/<name>/final.json are skipped; interrupted jobs resume from their checkpoint.
set -u
cd "$(dirname "$0")/.."
GPUS=${GPUS:-0}
SEEDS=${SEEDS:-0}
EXTRA=${EXTRA:-}
OUT=${OUT:-./runs}
mkdir -p "$OUT/_logs"

JOBS=()
for cfg in "$@"; do for s in $SEEDS; do JOBS+=("$cfg|$s"); done; done
echo "queue: ${#JOBS[@]} jobs on GPUs [$GPUS]"

worker() {   # $1 = gpu id, $2 = worker index, $3 = number of workers
  local gpu=$1 w=$2 nw=$3 i=0
  for job in "${JOBS[@]}"; do
    if (( i % nw == w )); then
      local cfg=${job%|*} seed=${job#*|}
      local name="$(basename "${cfg%.*}")_s${seed}"
      if [[ -f "$OUT/$name/final.json" ]]; then echo "[gpu $gpu] skip $name (done)"; else
        echo "[gpu $gpu] start $name $(date)"
        CUDA_VISIBLE_DEVICES=$gpu python -u -m ndsfw.train --config "$cfg" --seed "$seed" --out_dir "$OUT" $EXTRA \
          > "$OUT/_logs/$name.log" 2>&1
        echo "[gpu $gpu] end   $name rc=$? $(date)"
      fi
    fi
    i=$((i + 1))
  done
}

read -r -a G <<< "$GPUS"
for k in "${!G[@]}"; do worker "${G[$k]}" "$k" "${#G[@]}" & done
wait
echo "queue finished $(date)"
