#!/usr/bin/env bash
set -euo pipefail

# Cross-play training recipe using koh_rainbow_selfplay.py
#
# Workflow:
# 1) augment maps
# 2) bootstrap attack/defense against scripted opponents
# 3) alternate attack and defense training with opponent pools

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -f koh_env.py ]]; then
  echo "[error] missing koh_env.py in $ROOT_DIR" >&2
  echo "[hint] download koh_env.py from the competition platform and place it beside koh_baseline_template.py" >&2
  exit 1
fi

mkdir -p map_aug runs/pool_attack runs/pool_defense runs/final

PYTHON_BIN=${PYTHON_BIN:-python}
NUM_WORKERS=${NUM_WORKERS:-4}

"$PYTHON_BIN" augment_maps.py --input-dir map --output-dir map_aug

echo "[bootstrap] attack vs scripted"
"$PYTHON_BIN" koh_rainbow_selfplay.py \
  --role attack \
  --maps-dir map_aug \
  --episodes 5000 \
  --num-workers "$NUM_WORKERS" \
  --seed 0 \
  --opponent-scripted-prob 1.0 \
  --output runs/pool_attack/attack_bootstrap.safetensors

echo "[bootstrap] defense vs scripted"
"$PYTHON_BIN" koh_rainbow_selfplay.py \
  --role defense \
  --maps-dir map_aug \
  --episodes 5000 \
  --num-workers "$NUM_WORKERS" \
  --seed 0 \
  --opponent-scripted-prob 1.0 \
  --output runs/pool_defense/defense_bootstrap.safetensors

CYCLES=${1:-3}

for cycle in $(seq 1 "$CYCLES"); do
  echo "[cycle ${cycle}] train attack vs defense pool"
  "$PYTHON_BIN" koh_rainbow_selfplay.py \
    --role attack \
    --maps-dir map_aug \
    --episodes 6000 \
    --num-workers "$NUM_WORKERS" \
    --seed "$cycle" \
    --opponent-dir runs/pool_defense \
    --opponent-scripted-prob 0.25 \
    --output "runs/pool_attack/attack_cycle${cycle}.safetensors"

  echo "[cycle ${cycle}] train defense vs attack pool"
  "$PYTHON_BIN" koh_rainbow_selfplay.py \
    --role defense \
    --maps-dir map_aug \
    --episodes 6000 \
    --num-workers "$NUM_WORKERS" \
    --seed "$cycle" \
    --opponent-dir runs/pool_attack \
    --opponent-scripted-prob 0.25 \
    --output "runs/pool_defense/defense_cycle${cycle}.safetensors"
done

cp "runs/pool_attack/attack_cycle${CYCLES}.safetensors" "runs/final/attack_final.safetensors"
cp "runs/pool_defense/defense_cycle${CYCLES}.safetensors" "runs/final/defense_final.safetensors"

echo "done. final candidates: runs/final/attack_final.safetensors and runs/final/defense_final.safetensors"
