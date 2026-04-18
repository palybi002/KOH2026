#!/usr/bin/env bash
set -euo pipefail

# Fast training recipe for KOH2026 baseline.
# This script only provides commands; edit EPISODES/SEEDS as needed.

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -f koh_env.py ]]; then
  echo "[error] missing koh_env.py in $ROOT_DIR" >&2
  echo "[hint] download koh_env.py from the competition platform and place it beside koh_baseline_template.py" >&2
  exit 1
fi

PYTHON_BIN=${PYTHON_BIN:-python}

mkdir -p runs map_aug

echo "[1/4] map augmentation"
"$PYTHON_BIN" augment_maps.py --input-dir map --output-dir map_aug

echo "[2/4] warmup attack"
"$PYTHON_BIN" koh_baseline_template.py --role attack --map map/dust2.txt --episodes 1200 --seed 0 --output runs/attack_warmup_dust2.safetensors
"$PYTHON_BIN" koh_baseline_template.py --role attack --map map/sunset.txt --episodes 1200 --seed 0 --output runs/attack_warmup_sunset.safetensors
"$PYTHON_BIN" koh_baseline_template.py --role attack --map map/cache.txt --episodes 1200 --seed 0 --output runs/attack_warmup_cache.safetensors

echo "[3/4] warmup defense"
"$PYTHON_BIN" koh_baseline_template.py --role defense --map map/dust2.txt --episodes 1200 --seed 0 --output runs/defense_warmup_dust2.safetensors
"$PYTHON_BIN" koh_baseline_template.py --role defense --map map/sunset.txt --episodes 1200 --seed 0 --output runs/defense_warmup_sunset.safetensors
"$PYTHON_BIN" koh_baseline_template.py --role defense --map map/cache.txt --episodes 1200 --seed 0 --output runs/defense_warmup_cache.safetensors

echo "[4/4] main multi-seed training"
for seed in 0 1 2; do
  "$PYTHON_BIN" koh_baseline_template.py --role attack --maps-dir map_aug --episodes 12000 --seed "$seed" --output "runs/attack_seed${seed}.safetensors"
  "$PYTHON_BIN" koh_baseline_template.py --role defense --maps-dir map_aug --episodes 12000 --seed "$seed" --output "runs/defense_seed${seed}.safetensors"
done

echo "Done. Evaluate checkpoints and submit best robust pair."
