# KOH 2026 Fast-Training Strategy (Few-Hour Budget)

This plan is designed for the current folder setup:
- known maps: map/cache.txt, map/dust2.txt, map/sunset.txt
- baseline: koh_baseline_template.py
- target: train attack + defense models within a few hours, with better hidden-map robustness.

## 0. Algorithm Choice: PPO vs DQN

Short answer for this task setup:
- Prefer Rainbow-lite DQN over PPO for the first strong submission.

Reasoning:

1. Submission network is fixed (77 -> 256 -> 256 -> 18).
   - Full Rainbow variants that change architecture are not allowed directly.
   - PPO is legal in theory, but needs more stable on-policy rollout budget.

2. Training-time budget is only a few hours.
   - Off-policy DQN reuses replay data and is usually more sample-efficient here.

3. Environment has useful action masks and sparse win signal.
   - Double DQN + PER + n-step + masked action selection gives a large practical gain.

Implemented trainer for this choice:
- koh_rainbow_selfplay.py

## 1. Core Constraints and Their Tactical Meaning

1. Shooting resolves before movement in each step.
   - Holding and pre-aiming lanes is high value.
   - Running into straight corridors is high risk.

2. Fire is orthogonal, range 5, with cooldown 2.
   - Short peek-fire rhythms and crossfire pairs matter.
   - Random continuous shooting wastes cooldown windows.

3. Plant/defuse need 3 consecutive stay actions.
   - Team split roles are required:
     one player anchors objective, one player screens lanes.

4. Hidden maps exist.
   - Overfitting to exact coordinates is dangerous.
   - We must train on transformed maps and mixed opponents.

## 2. High-Probability Win Pattern by Role

### Attack (T)

1. Early phase: two-player spacing, no stack entry.
   - Avoid both agents entering the same choke simultaneously.
   - If one agent has visible enemy, second agent should not mirror the same line.

2. Mid phase: choose site by path + pressure.
   - Prefer the site with smaller path_dist feature for at least one attacker.
   - If one lane is contested (enemy visible), second attacker should pressure alternate lane.

3. Post-plant: one sticks, one holds angle.
   - Do not send both players off-site after plant.
   - Win condition is timer, not full wipe.

### Defense (CT)

1. Default setup: one per site axis, avoid over-rotate.
2. Deny plant progress first, kills second.
3. Retake protocol after plant:
   - one starts/pressures defuse,
   - one swings for anti-peek / trade coverage.

## 3. Training Recipe (4 to 6 Hours)

Use one GPU machine. If more GPUs are available, run seeds in parallel.

### Stage A (Warmup, 20 to 30 min per role)

Goal: quickly learn legal movement/fire rhythms and objective mechanics.

1. Train each role on single known map for short run.
2. Use 3 maps independently, short episodes each.
3. Keep all checkpoints.

Suggested run per role:
- 3 maps x 1200 episodes (fast warmup)

### Stage B (Generalization Core, 2 to 3 hours per role)

Goal: reduce coordinate overfit.

1. Expand map pool using geometric transforms (rotation/flip/transpose).
2. Train on mixed full pool.
3. Train 3 to 5 seeds per role.

Suggested run per role:
- 8000 to 15000 episodes per seed on augmented pool
- 3 seeds minimum, 5 seeds preferred

### Stage C (Short Finetune, 30 to 60 min per role)

Goal: stabilize objective decisions.

1. Continue from best Stage B checkpoint.
2. Lower epsilon floor and learning rate manually (if code is edited).
3. Focus on mixed original + augmented maps.

## 4. Opponent Strategy During Training

Current baseline trains against scripted opponents only.
For stronger hidden-map performance, use an opponent pool if possible:

1. scripted opponent
2. latest checkpoint snapshot
3. random checkpoint from top-N historical checkpoints

Reason:
- scripted-only training can exploit deterministic behavior and fail in mirror matches.

If you do not modify code, still run multi-seed training and keep many checkpoints.

## 5. Model Selection (Critical)

Do not submit last checkpoint directly.
Run offline league evaluation and submit the best robust checkpoint.

### Evaluation Protocol

1. Candidate set:
   - top checkpoints from each seed (attack and defense separately)

2. Match matrix:
   - each candidate vs scripted baseline
   - candidate vs candidate (cross-play)
   - evaluate on original + transformed maps

3. Metric:
   - weighted score = 0.5 * win_rate + 0.3 * objective_success + 0.2 * survival_margin
   - objective_success:
     - attack: plant then explode rate
     - defense: deny/defuse rate

4. Final pick:
   - choose checkpoint with best worst-case map score,
     not only best average.

## 6. Practical Command Plan

### 6.1 Generate augmented maps

Run once:

python augment_maps.py --input-dir map --output-dir map_aug

### 6.2 Warmup (example)

python koh_baseline_template.py --role attack --map map/dust2.txt --episodes 1200 --output runs/attack_warmup_dust2.safetensors
python koh_baseline_template.py --role attack --map map/sunset.txt --episodes 1200 --output runs/attack_warmup_sunset.safetensors
python koh_baseline_template.py --role attack --map map/cache.txt --episodes 1200 --output runs/attack_warmup_cache.safetensors

python koh_baseline_template.py --role defense --map map/dust2.txt --episodes 1200 --output runs/defense_warmup_dust2.safetensors
python koh_baseline_template.py --role defense --map map/sunset.txt --episodes 1200 --output runs/defense_warmup_sunset.safetensors
python koh_baseline_template.py --role defense --map map/cache.txt --episodes 1200 --output runs/defense_warmup_cache.safetensors

### 6.3 Main generalization training (multi-seed)

python koh_baseline_template.py --role attack --maps-dir map_aug --episodes 12000 --seed 0 --output runs/attack_seed0.safetensors
python koh_baseline_template.py --role attack --maps-dir map_aug --episodes 12000 --seed 1 --output runs/attack_seed1.safetensors
python koh_baseline_template.py --role attack --maps-dir map_aug --episodes 12000 --seed 2 --output runs/attack_seed2.safetensors

python koh_baseline_template.py --role defense --maps-dir map_aug --episodes 12000 --seed 0 --output runs/defense_seed0.safetensors
python koh_baseline_template.py --role defense --maps-dir map_aug --episodes 12000 --seed 1 --output runs/defense_seed1.safetensors
python koh_baseline_template.py --role defense --maps-dir map_aug --episodes 12000 --seed 2 --output runs/defense_seed2.safetensors

### 6.4 Cross-play recipe (recommended)

Use the cycle script:

bash train_crossplay_cycle.sh 3

This alternates attack/defense training and forms opponent pools automatically.

## 7. Minimal Code Tweaks Worth Doing (Optional but Recommended)

If your teammate can edit baseline code quickly, prioritize these two tweaks:

1. Masked greedy action at inference-time action selection.
   - During argmax selection, set invalid-action logits to very small value.
   - This usually improves sample efficiency and reduces random illegal behavior.

2. Checkpoint every N episodes plus best-recent-average reward snapshot.
   - Enables better model selection and rollback.

These are low-risk changes that keep submission architecture unchanged.

## 8. Expected Outcomes

With the above pipeline (multi-seed + map transforms + checkpoint selection):

1. Better robustness to unseen map geometry.
2. More stable objective completion than pure kill-chasing.
3. Noticeable uplift over single-map or single-seed baseline.

---

If needed, add a second pass focused on role asymmetry:
- Attack pass: extra reward on post-plant timer control.
- Defense pass: extra reward on pre-plant progress denial.
