#!/usr/bin/env bash
set -euo pipefail

# PPO cross-play training with per-iteration checkpoint saving.
#
# Supports repeated training and winner-data reuse via weighted map dirs.
# The caller can pass ATTACK_MAPS_DIR / DEFENSE_MAPS_DIR; otherwise uses map_aug.

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT_DIR"

if [[ ! -f koh_env.py ]]; then
  echo "[error] missing koh_env.py in $ROOT_DIR" >&2
  echo "[hint] download koh_env.py from the competition platform and place it beside koh_baseline_template.py" >&2
  exit 1
fi

PYTHON_BIN=${PYTHON_BIN:-python}
NUM_WORKERS=${NUM_WORKERS:-8}
CYCLES=${1:-${CYCLES:-2}}
EPISODES_PER_ITER=${EPISODES_PER_ITER:-1200}
TRAIN_REPEATS=${TRAIN_REPEATS:-2}
SAVE_EVERY_ITER=${SAVE_EVERY_ITER:-1}

mkdir -p map_aug runs/final runs/ppo_attack runs/ppo_defense runs/snapshots/attack runs/snapshots/defense

"$PYTHON_BIN" augment_maps.py --input-dir map --output-dir map_aug

ATTACK_MAPS_DIR=${ATTACK_MAPS_DIR:-map_aug}
DEFENSE_MAPS_DIR=${DEFENSE_MAPS_DIR:-map_aug}

attack_init=""
defense_init=""

for cycle in $(seq 1 "$CYCLES"); do
  echo "[cycle ${cycle}] attack training (${TRAIN_REPEATS} repeats)"
  for rep in $(seq 1 "$TRAIN_REPEATS"); do
    out_attack="runs/ppo_attack/attack_cycle${cycle}_rep${rep}.safetensors"
    cmd=(
      "$PYTHON_BIN" koh_ppo_selfplay.py
      --role attack
      --maps-dir "$ATTACK_MAPS_DIR"
      --episodes "$EPISODES_PER_ITER"
      --num-workers "$NUM_WORKERS"
      --seed "$((1000 + cycle * 100 + rep))"
      --opponent-scripted-prob 0.35
      --save-every "$SAVE_EVERY_ITER"
      --snapshots-dir runs/snapshots/attack
      --output "$out_attack"
    )
    if [[ -n "$attack_init" ]]; then
      cmd+=(--init-model "$attack_init")
    fi
    if [[ -d runs/ppo_defense ]]; then
      cmd+=(--opponent-dir runs/ppo_defense)
    fi
    "${cmd[@]}"
    attack_init="$out_attack"
  done

  echo "[cycle ${cycle}] defense training (${TRAIN_REPEATS} repeats)"
  for rep in $(seq 1 "$TRAIN_REPEATS"); do
    out_defense="runs/ppo_defense/defense_cycle${cycle}_rep${rep}.safetensors"
    cmd=(
      "$PYTHON_BIN" koh_ppo_selfplay.py
      --role defense
      --maps-dir "$DEFENSE_MAPS_DIR"
      --episodes "$EPISODES_PER_ITER"
      --num-workers "$NUM_WORKERS"
      --seed "$((2000 + cycle * 100 + rep))"
      --opponent-scripted-prob 0.35
      --save-every "$SAVE_EVERY_ITER"
      --snapshots-dir runs/snapshots/defense
      --output "$out_defense"
    )
    if [[ -n "$defense_init" ]]; then
      cmd+=(--init-model "$defense_init")
    fi
    if [[ -d runs/ppo_attack ]]; then
      cmd+=(--opponent-dir runs/ppo_attack)
    fi
    "${cmd[@]}"
    defense_init="$out_defense"
  done
done

if [[ -z "$attack_init" || -z "$defense_init" ]]; then
  echo "[error] PPO training did not produce final checkpoints" >&2
  exit 1
fi

cp "$attack_init" runs/final/attack_final.safetensors
cp "$defense_init" runs/final/defense_final.safetensors

echo "[done] final models: runs/final/attack_final.safetensors runs/final/defense_final.safetensors"
