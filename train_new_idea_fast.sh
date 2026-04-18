#!/usr/bin/env bash
set -euo pipefail

# Fast launcher for the new strategy:
# specialist per-map -> model soup -> unified crossplay finetune.
#
# Usage examples:
#   bash train_new_idea_fast.sh
#   NUM_WORKERS=12 FAST_MODE=turbo CYCLES=2 bash train_new_idea_fast.sh
#   PYTHON_BIN=/path/to/python MAPS_DIR=map bash train_new_idea_fast.sh

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -f koh_env.py ]]; then
  echo "[error] missing koh_env.py in $ROOT_DIR" >&2
  echo "[hint] download koh_env.py from the competition platform and place it beside koh_baseline_template.py" >&2
  exit 1
fi

PYTHON_BIN=${PYTHON_BIN:-python}
MAPS_DIR=${MAPS_DIR:-map}
NUM_WORKERS=${NUM_WORKERS:-8}
FAST_MODE=${FAST_MODE:-fast}
CYCLES=${CYCLES:-1}
SEED=${SEED:-0}
USE_AUG_MAPS=${USE_AUG_MAPS:-0}

case "$FAST_MODE" in
  turbo)
    SPECIALIST_EPISODES=${SPECIALIST_EPISODES:-900}
    UNIFIED_EPISODES=${UNIFIED_EPISODES:-2200}
    ;;
  fast)
    SPECIALIST_EPISODES=${SPECIALIST_EPISODES:-1200}
    UNIFIED_EPISODES=${UNIFIED_EPISODES:-3200}
    ;;
  standard)
    SPECIALIST_EPISODES=${SPECIALIST_EPISODES:-1800}
    UNIFIED_EPISODES=${UNIFIED_EPISODES:-5000}
    ;;
  *)
    echo "[error] FAST_MODE must be one of: turbo|fast|standard" >&2
    exit 1
    ;;
esac

if [[ "$NUM_WORKERS" -lt 1 ]]; then
  echo "[error] NUM_WORKERS must be >= 1" >&2
  exit 1
fi

AUG_FLAG="--no-use-aug-maps"
if [[ "$USE_AUG_MAPS" == "1" ]]; then
  AUG_FLAG="--use-aug-maps"
fi

mkdir -p runs

echo "[config] python=$PYTHON_BIN"
echo "[config] maps_dir=$MAPS_DIR"
echo "[config] workers=$NUM_WORKERS"
echo "[config] fast_mode=$FAST_MODE"
echo "[config] specialist_episodes=$SPECIALIST_EPISODES"
echo "[config] unified_episodes=$UNIFIED_EPISODES"
echo "[config] cycles=$CYCLES"
echo "[config] seed=$SEED"
echo "[config] use_aug_maps=$USE_AUG_MAPS"

# Keep CPU backend from oversubscribing when rollouts already use multi-worker threads.
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export MKL_NUM_THREADS=${MKL_NUM_THREADS:-1}
export NUM_WORKERS

"$PYTHON_BIN" koh_rainbow_specialist_pipeline.py \
  --python-bin "$PYTHON_BIN" \
  --project-dir "$ROOT_DIR" \
  --maps-dir "$MAPS_DIR" \
  --num-workers "$NUM_WORKERS" \
  --specialist-episodes "$SPECIALIST_EPISODES" \
  --unified-episodes "$UNIFIED_EPISODES" \
  --cycles "$CYCLES" \
  --seed "$SEED" \
  "$AUG_FLAG"

echo "[done] final models: runs/final/attack_final.safetensors runs/final/defense_final.safetensors"
