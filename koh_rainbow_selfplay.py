"""
Rainbow-lite DQN trainer for KOH2026.

What is included (compatible with fixed submission architecture):
- Double DQN target computation
- Prioritized Experience Replay (PER)
- N-step return support
- Action-mask-aware exploration and greedy action selection
- Optional opponent pool (scripted + frozen checkpoints) for cross-play training

What is intentionally NOT included:
- Dueling head / NoisyNet / C51 distributional head
  These change the model/output structure and can conflict with strict submission loading.
"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save

from koh_baseline_template import (
    ACTION_COUNT,
    ACTION_STAY,
    OBSERVATION_DIM,
    PLAYER_OBS_DIM,
    ROLE,
    DQN,
    KOHTeamEnv,
    ScriptedAttackPolicy,
    ScriptedDefensePolicy,
    load_map_pool,
    player_alive,
)


# -----------------------------
# Action-mask helpers
# -----------------------------

def _player_action_mask_np(obs: np.ndarray, player_idx: int) -> np.ndarray:
    start = player_idx * PLAYER_OBS_DIM + 25
    return (obs[start : start + ACTION_COUNT] > 0.5).astype(np.bool_)


def _player_action_mask_t(obs_t: torch.Tensor, player_idx: int) -> torch.Tensor:
    start = player_idx * PLAYER_OBS_DIM + 25
    return obs_t[:, start : start + ACTION_COUNT] > 0.5


def _masked_argmax_batch(logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    masked_logits = logits.masked_fill(~mask, -1e9)
    actions = masked_logits.argmax(dim=1, keepdim=True)
    fallback = torch.full_like(actions, ACTION_STAY)
    has_valid = mask.any(dim=1, keepdim=True)
    return torch.where(has_valid, actions, fallback)


def _select_player_action(
    logits: torch.Tensor,
    mask: np.ndarray,
    epsilon: float,
) -> int:
    valid = np.flatnonzero(mask)
    if valid.size == 0:
        return ACTION_STAY

    if random.random() < epsilon:
        return int(np.random.choice(valid))

    mask_t = torch.as_tensor(mask, dtype=torch.bool, device=logits.device)
    masked_logits = logits.masked_fill(~mask_t, -1e9)
    return int(masked_logits.argmax().item())


def select_actions_masked(
    model: DQN,
    state: np.ndarray,
    epsilon: float,
    device: torch.device,
) -> tuple[int, int]:
    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        logits = model(state_t)[0]

    if player_alive(state, 0):
        mask0 = _player_action_mask_np(state, 0)
        a1 = _select_player_action(logits[:ACTION_COUNT], mask0, epsilon)
    else:
        a1 = ACTION_STAY

    if player_alive(state, 1):
        mask1 = _player_action_mask_np(state, 1)
        a2 = _select_player_action(logits[ACTION_COUNT:], mask1, epsilon)
    else:
        a2 = ACTION_STAY

    return a1, a2


# -----------------------------
# Opponent policies (scripted + checkpoints)
# -----------------------------

class FrozenDQNPolicy:
    def __init__(self, checkpoint_path: Path, device: torch.device):
        self.path = checkpoint_path
        self.device = device
        self.model = DQN().to(device)
        state_dict = safetensors_load(str(checkpoint_path))
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def choose_action(self, observation: np.ndarray) -> tuple[int, int]:
        return select_actions_masked(self.model, observation, epsilon=0.0, device=self.device)


class OpponentPoolPolicy:
    def __init__(
        self,
        scripted_policy,
        rng: np.random.Generator,
        checkpoint_dir: Optional[Path] = None,
        scripted_prob: float = 0.4,
        max_models: int = 8,
        device: Optional[torch.device] = None,
    ):
        self.scripted_policy = scripted_policy
        self.rng = rng
        self.checkpoint_dir = checkpoint_dir
        self.scripted_prob = float(np.clip(scripted_prob, 0.0, 1.0))
        self.max_models = max_models
        self.device = device or torch.device("cpu")

        self._fingerprint: tuple = tuple()
        self._frozen_policies: list[FrozenDQNPolicy] = []
        self._active_policy = scripted_policy

        self.refresh()

    def _discover_paths(self) -> list[Path]:
        if self.checkpoint_dir is None or not self.checkpoint_dir.exists():
            return []
        paths = sorted(
            self.checkpoint_dir.glob("*.safetensors"),
            key=lambda p: p.stat().st_mtime_ns,
            reverse=True,
        )
        return paths[: self.max_models]

    def refresh(self) -> None:
        paths = self._discover_paths()
        fingerprint = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in paths)
        if fingerprint == self._fingerprint:
            return

        self._frozen_policies = [FrozenDQNPolicy(path, self.device) for path in paths]
        self._fingerprint = fingerprint

    def on_episode_start(self) -> None:
        if not self._frozen_policies:
            self._active_policy = self.scripted_policy
            return

        use_scripted = self.rng.random() < self.scripted_prob
        if use_scripted:
            self._active_policy = self.scripted_policy
            return

        idx = int(self.rng.integers(0, len(self._frozen_policies)))
        self._active_policy = self._frozen_policies[idx]

    def choose_action(self, observation: np.ndarray) -> tuple[int, int]:
        return self._active_policy.choose_action(observation)

    @property
    def loaded_checkpoint_count(self) -> int:
        return len(self._frozen_policies)


# -----------------------------
# Rainbow-lite replay machinery
# -----------------------------

class NStepAccumulator:
    def __init__(self, n_step: int, gamma: float):
        self.n_step = max(1, n_step)
        self.gamma = gamma
        self.buffer: deque = deque()

    def reset(self) -> None:
        self.buffer.clear()

    def append(
        self,
        state: np.ndarray,
        action_p1: int,
        action_p2: int,
        reward: float,
        next_state: np.ndarray,
        done: float,
    ) -> list[tuple[np.ndarray, int, int, float, np.ndarray, float, float]]:
        self.buffer.append((state, action_p1, action_p2, reward, next_state, done))
        out: list[tuple[np.ndarray, int, int, float, np.ndarray, float, float]] = []

        if done >= 0.5:
            while self.buffer:
                out.append(self._build_transition())
                self.buffer.popleft()
            return out

        if len(self.buffer) >= self.n_step:
            out.append(self._build_transition())
            self.buffer.popleft()

        return out

    def _build_transition(self) -> tuple[np.ndarray, int, int, float, np.ndarray, float, float]:
        first_state, first_a1, first_a2, _, _, _ = self.buffer[0]
        total_reward = 0.0
        last_next_state = self.buffer[0][4]
        done_flag = 0.0
        steps = 0

        for idx, (_, _, _, reward, next_state, done) in enumerate(self.buffer):
            total_reward += (self.gamma**idx) * float(reward)
            last_next_state = next_state
            steps = idx + 1
            if done >= 0.5 or steps >= self.n_step:
                done_flag = float(done)
                break

        discount = self.gamma**steps
        return (
            np.asarray(first_state, dtype=np.float32),
            int(first_a1),
            int(first_a2),
            float(total_reward),
            np.asarray(last_next_state, dtype=np.float32),
            done_flag,
            float(discount),
        )


class PrioritizedReplayBuffer:
    def __init__(
        self,
        capacity: int = 100_000,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_frames: int = 300_000,
        eps: float = 1e-6,
    ):
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = max(1, beta_frames)
        self.eps = eps

        self.storage: list[tuple[np.ndarray, int, int, float, np.ndarray, float, float]] = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0
        self.frame = 1

    def __len__(self) -> int:
        return len(self.storage)

    def push(
        self,
        state: np.ndarray,
        action_p1: int,
        action_p2: int,
        reward: float,
        next_state: np.ndarray,
        done: float,
        discount: float,
    ) -> None:
        max_prio = float(self.priorities[: len(self.storage)].max()) if self.storage else 1.0

        data = (
            np.asarray(state, dtype=np.float32),
            int(action_p1),
            int(action_p2),
            float(reward),
            np.asarray(next_state, dtype=np.float32),
            float(done),
            float(discount),
        )

        if len(self.storage) < self.capacity:
            self.storage.append(data)
        else:
            self.storage[self.pos] = data

        self.priorities[self.pos] = max(max_prio, self.eps)
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size: int):
        size = len(self.storage)
        if size == 0:
            raise ValueError("Cannot sample from an empty replay buffer")

        prios = self.priorities[:size]
        probs = np.power(prios, self.alpha)
        probs_sum = float(probs.sum())
        if probs_sum <= 0.0:
            probs = np.ones_like(probs) / float(size)
        else:
            probs = probs / probs_sum

        indices = np.random.choice(size, batch_size, p=probs)
        samples = [self.storage[idx] for idx in indices]

        beta = min(1.0, self.beta_start + (1.0 - self.beta_start) * (self.frame / self.beta_frames))
        self.frame += 1

        weights = np.power(size * probs[indices], -beta)
        weights /= weights.max() + 1e-12

        states, a1, a2, rewards, next_states, dones, discounts = zip(*samples)
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(a1, dtype=np.int64),
            np.asarray(a2, dtype=np.int64),
            np.asarray(rewards, dtype=np.float32),
            np.asarray(next_states, dtype=np.float32),
            np.asarray(dones, dtype=np.float32),
            np.asarray(discounts, dtype=np.float32),
            np.asarray(indices, dtype=np.int64),
            np.asarray(weights, dtype=np.float32),
        )

    def update_priorities(self, indices: np.ndarray, priorities: np.ndarray) -> None:
        for idx, priority in zip(indices, priorities):
            self.priorities[int(idx)] = max(float(priority), self.eps)


# -----------------------------
# Optimization (Double DQN + PER)
# -----------------------------

def optimize_model(
    policy_net: DQN,
    target_net: DQN,
    optimizer: optim.Optimizer,
    replay_buffer: PrioritizedReplayBuffer,
    batch_size: int,
    device: torch.device,
    grad_clip: float,
) -> Optional[float]:
    if len(replay_buffer) < batch_size:
        return None

    (
        states,
        actions_p1,
        actions_p2,
        rewards,
        next_states,
        dones,
        discounts,
        indices,
        weights,
    ) = replay_buffer.sample(batch_size)

    s_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    ns_t = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    r_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
    d_t = torch.as_tensor(dones, dtype=torch.float32, device=device).unsqueeze(1)
    g_t = torch.as_tensor(discounts, dtype=torch.float32, device=device).unsqueeze(1)
    w_t = torch.as_tensor(weights, dtype=torch.float32, device=device).unsqueeze(1)

    a1_t = torch.as_tensor(actions_p1, dtype=torch.int64, device=device).unsqueeze(1)
    a2_t = torch.as_tensor(actions_p2, dtype=torch.int64, device=device).unsqueeze(1)

    p1_alive_t = (s_t[:, 0] > 0.5).float().unsqueeze(1)
    p2_alive_t = (s_t[:, PLAYER_OBS_DIM] > 0.5).float().unsqueeze(1)
    p1_alive_next = (ns_t[:, 0] > 0.5).float().unsqueeze(1)
    p2_alive_next = (ns_t[:, PLAYER_OBS_DIM] > 0.5).float().unsqueeze(1)

    all_q = policy_net(s_t)
    q_p1 = all_q[:, :ACTION_COUNT].gather(1, a1_t)
    q_p2 = all_q[:, ACTION_COUNT:].gather(1, a2_t)

    with torch.no_grad():
        policy_next = policy_net(ns_t)
        target_next = target_net(ns_t)

        mask_p1_next = _player_action_mask_t(ns_t, 0)
        mask_p2_next = _player_action_mask_t(ns_t, 1)

        next_a1 = _masked_argmax_batch(policy_next[:, :ACTION_COUNT], mask_p1_next)
        next_a2 = _masked_argmax_batch(policy_next[:, ACTION_COUNT:], mask_p2_next)

        next_q_p1 = target_next[:, :ACTION_COUNT].gather(1, next_a1) * p1_alive_next
        next_q_p2 = target_next[:, ACTION_COUNT:].gather(1, next_a2) * p2_alive_next

        alive_next = (p1_alive_next + p2_alive_next).clamp(min=1.0)
        boot = (next_q_p1 + next_q_p2) / alive_next
        target_q = r_t + g_t * boot * (1.0 - d_t)

    loss_p1 = F.smooth_l1_loss(q_p1, target_q, reduction="none") * p1_alive_t
    loss_p2 = F.smooth_l1_loss(q_p2, target_q, reduction="none") * p2_alive_t
    alive_now = (p1_alive_t + p2_alive_t).clamp(min=1.0)

    per_sample_loss = (loss_p1 + loss_p2) / alive_now
    loss = (per_sample_loss * w_t).mean()

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(policy_net.parameters(), grad_clip)
    optimizer.step()

    td_p1 = (q_p1 - target_q).abs() * p1_alive_t
    td_p2 = (q_p2 - target_q).abs() * p2_alive_t
    td_mix = ((td_p1 + td_p2) / alive_now).detach().squeeze(1).cpu().numpy()
    replay_buffer.update_priorities(indices, td_mix + 1e-6)

    return float(loss.item())


# -----------------------------
# Training
# -----------------------------

def _default_scripted_enemy(role: ROLE):
    return ScriptedDefensePolicy() if role == "attack" else ScriptedAttackPolicy()


def _episode_metrics(role: ROLE, result: dict) -> tuple[float, float, float, str]:
    if role == "attack":
        enemy_alive = int(bool(result.get("ct1_alive"))) + int(bool(result.get("ct2_alive")))
    else:
        enemy_alive = int(bool(result.get("t1_alive"))) + int(bool(result.get("t2_alive")))

    kills = float(max(0, 2 - enemy_alive))
    planted = float(bool(result.get("bomb_planted")))
    defused = float(result.get("reason") == "bomb_defused")
    reason = str(result.get("reason", "unknown"))
    return kills, planted, defused, reason


@dataclass
class RolloutWorker:
    env: KOHTeamEnv
    opponent_pool: OpponentPoolPolicy
    nstep: NStepAccumulator
    state: np.ndarray
    episode_reward: float = 0.0
    last_result: Optional[dict] = None
    episode_id: int = -1
    active: bool = False


def _start_worker_episode(worker: RolloutWorker, episode_id: int, args: argparse.Namespace) -> None:
    if episode_id % args.opponent_refresh_interval == 0:
        worker.opponent_pool.refresh()
    worker.opponent_pool.on_episode_start()
    worker.state = worker.env.reset()
    worker.nstep.reset()
    worker.episode_reward = 0.0
    worker.last_result = {}
    worker.episode_id = episode_id
    worker.active = True


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    map_pool = load_map_pool(args.map_file, args.maps_dir)
    print("loaded maps:", ", ".join(layout.name for layout in map_pool))

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device={device}")

    policy_net = DQN(input_dim=OBSERVATION_DIM, output_dim=ACTION_COUNT * 2).to(device)
    target_net = DQN(input_dim=OBSERVATION_DIM, output_dim=ACTION_COUNT * 2).to(device)

    if args.init_model:
        init_path = Path(args.init_model)
        if not init_path.exists():
            raise FileNotFoundError(f"init model not found: {init_path}")
        init_state = safetensors_load(str(init_path))
        policy_net.load_state_dict(init_state, strict=True)

    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=args.lr)
    replay_buffer = PrioritizedReplayBuffer(
        capacity=args.buffer_capacity,
        alpha=args.per_alpha,
        beta_start=args.per_beta_start,
        beta_frames=args.per_beta_frames,
    )
    nstep = NStepAccumulator(n_step=args.n_step, gamma=args.gamma)

    epsilon = args.epsilon_start
    epsilon_min = args.epsilon_min
    epsilon_decay = args.epsilon_decay

    snapshots_dir = Path(args.snapshots_dir) if args.snapshots_dir else None
    if snapshots_dir is not None:
        snapshots_dir.mkdir(parents=True, exist_ok=True)

    recent_rewards: deque[float] = deque(maxlen=50)
    recent_wins: deque[float] = deque(maxlen=100)
    recent_losses: deque[float] = deque(maxlen=500)
    recent_kills: deque[float] = deque(maxlen=100)
    recent_plants: deque[float] = deque(maxlen=100)
    recent_defuses: deque[float] = deque(maxlen=100)

    global_step = 0

    def _log_progress(
        ep_idx: int,
        episode_reward: float,
        opp_count: int,
        workers: int,
        ep_kills: float,
        ep_planted: float,
        ep_defused: float,
        reason: str,
    ) -> None:
        avg_reward = sum(recent_rewards) / max(len(recent_rewards), 1)
        avg_loss = sum(recent_losses) / max(len(recent_losses), 1)
        win_rate = sum(recent_wins) / max(len(recent_wins), 1)
        avg_kills = sum(recent_kills) / max(len(recent_kills), 1)
        plant_rate = sum(recent_plants) / max(len(recent_plants), 1)
        defuse_rate = sum(recent_defuses) / max(len(recent_defuses), 1)
        print(
            f"ep={ep_idx:5d} reward={episode_reward:8.2f} avg50={avg_reward:8.2f} "
            f"win100={win_rate:6.3f} eps={epsilon:6.4f} "
            f"loss={avg_loss:8.5f} kills_ep={ep_kills:4.1f} kills100={avg_kills:4.2f} "
            f"plant_ep={ep_planted:3.0f} plant100={plant_rate:5.3f} "
            f"defuse_ep={ep_defused:3.0f} defuse100={defuse_rate:5.3f} "
            f"reason={reason} buf={len(replay_buffer):6d} opp_ckpt={opp_count} workers={workers}"
        )

    if args.num_workers <= 1:
        env = KOHTeamEnv(role=args.role, seed=args.seed, map_pool=map_pool)
        opponent_pool = OpponentPoolPolicy(
            scripted_policy=_default_scripted_enemy(args.role),
            rng=np.random.default_rng(args.seed + 12345),
            checkpoint_dir=Path(args.opponent_dir) if args.opponent_dir else None,
            scripted_prob=args.opponent_scripted_prob,
            max_models=args.max_opponent_models,
            device=device,
        )
        env.enemy_policy = opponent_pool

        for episode in range(args.episodes):
            if episode % args.opponent_refresh_interval == 0:
                opponent_pool.refresh()

            opponent_pool.on_episode_start()
            state = env.reset()
            done = False
            episode_reward = 0.0
            last_result: dict = {}
            nstep.reset()

            while not done:
                action_p1, action_p2 = select_actions_masked(policy_net, state, epsilon, device)
                next_state, reward, done, result = env.step(action_p1, action_p2)
                last_result = result

                if args.reward_clip > 0.0:
                    reward = float(np.clip(reward, -args.reward_clip, args.reward_clip))

                transitions = nstep.append(
                    state=state,
                    action_p1=action_p1,
                    action_p2=action_p2,
                    reward=reward,
                    next_state=next_state,
                    done=float(done),
                )
                for t_state, t_a1, t_a2, t_reward, t_next, t_done, t_discount in transitions:
                    replay_buffer.push(
                        state=t_state,
                        action_p1=t_a1,
                        action_p2=t_a2,
                        reward=t_reward,
                        next_state=t_next,
                        done=t_done,
                        discount=t_discount,
                    )

                loss = None
                if global_step % args.train_every == 0:
                    loss = optimize_model(
                        policy_net=policy_net,
                        target_net=target_net,
                        optimizer=optimizer,
                        replay_buffer=replay_buffer,
                        batch_size=args.batch_size,
                        device=device,
                        grad_clip=args.grad_clip,
                    )
                if loss is not None:
                    recent_losses.append(loss)

                global_step += 1
                if global_step % args.target_update_interval == 0:
                    target_net.load_state_dict(policy_net.state_dict())

                epsilon = max(epsilon_min, epsilon * epsilon_decay)

                state = next_state
                episode_reward += reward

            recent_rewards.append(episode_reward)
            winner = last_result.get("winner")
            is_win = float(
                (args.role == "attack" and winner == "attacker")
                or (args.role == "defense" and winner == "defender")
            )
            recent_wins.append(is_win)
            ep_kills, ep_planted, ep_defused, reason = _episode_metrics(args.role, last_result)
            recent_kills.append(ep_kills)
            recent_plants.append(ep_planted)
            recent_defuses.append(ep_defused)

            if args.save_every > 0 and snapshots_dir is not None and (episode + 1) % args.save_every == 0:
                snap_path = snapshots_dir / f"{args.role}_ep{episode+1:05d}.safetensors"
                safetensors_save(policy_net.state_dict(), str(snap_path))

            if (episode + 1) % args.log_interval == 0:
                _log_progress(
                    episode + 1,
                    episode_reward,
                    opponent_pool.loaded_checkpoint_count,
                    1,
                    ep_kills,
                    ep_planted,
                    ep_defused,
                    reason,
                )
    else:
        worker_count = min(args.num_workers, args.episodes)
        opponent_device = torch.device("cpu")
        workers: list[RolloutWorker] = []

        for worker_idx in range(worker_count):
            worker_seed = args.seed + 100_003 * (worker_idx + 1)
            env_worker = KOHTeamEnv(role=args.role, seed=worker_seed, map_pool=map_pool)
            opponent_pool = OpponentPoolPolicy(
                scripted_policy=_default_scripted_enemy(args.role),
                rng=np.random.default_rng(worker_seed + 12345),
                checkpoint_dir=Path(args.opponent_dir) if args.opponent_dir else None,
                scripted_prob=args.opponent_scripted_prob,
                max_models=args.max_opponent_models,
                device=opponent_device,
            )
            env_worker.enemy_policy = opponent_pool
            workers.append(
                RolloutWorker(
                    env=env_worker,
                    opponent_pool=opponent_pool,
                    nstep=NStepAccumulator(n_step=args.n_step, gamma=args.gamma),
                    state=np.zeros((OBSERVATION_DIM,), dtype=np.float32),
                )
            )

        episodes_started = 0
        episodes_completed = 0

        for worker in workers:
            if episodes_started >= args.episodes:
                break
            _start_worker_episode(worker, episodes_started, args)
            episodes_started += 1

        with ThreadPoolExecutor(max_workers=worker_count) as executor:
            while episodes_completed < args.episodes:
                active_workers = [worker for worker in workers if worker.active]
                if not active_workers:
                    break

                future_map = {}
                for worker in active_workers:
                    action_p1, action_p2 = select_actions_masked(policy_net, worker.state, epsilon, device)
                    future = executor.submit(worker.env.step, action_p1, action_p2)
                    future_map[future] = (worker, action_p1, action_p2)

                for future in as_completed(future_map):
                    worker, action_p1, action_p2 = future_map[future]
                    next_state, reward, done, result = future.result()

                    if args.reward_clip > 0.0:
                        reward = float(np.clip(reward, -args.reward_clip, args.reward_clip))

                    transitions = worker.nstep.append(
                        state=worker.state,
                        action_p1=action_p1,
                        action_p2=action_p2,
                        reward=reward,
                        next_state=next_state,
                        done=float(done),
                    )
                    for t_state, t_a1, t_a2, t_reward, t_next, t_done, t_discount in transitions:
                        replay_buffer.push(
                            state=t_state,
                            action_p1=t_a1,
                            action_p2=t_a2,
                            reward=t_reward,
                            next_state=t_next,
                            done=t_done,
                            discount=t_discount,
                        )

                    loss = None
                    if global_step % args.train_every == 0:
                        loss = optimize_model(
                            policy_net=policy_net,
                            target_net=target_net,
                            optimizer=optimizer,
                            replay_buffer=replay_buffer,
                            batch_size=args.batch_size,
                            device=device,
                            grad_clip=args.grad_clip,
                        )
                    if loss is not None:
                        recent_losses.append(loss)

                    global_step += 1
                    if global_step % args.target_update_interval == 0:
                        target_net.load_state_dict(policy_net.state_dict())

                    epsilon = max(epsilon_min, epsilon * epsilon_decay)

                    worker.state = next_state
                    worker.episode_reward += reward
                    worker.last_result = result

                    if done:
                        episodes_completed += 1

                        recent_rewards.append(worker.episode_reward)
                        winner = (worker.last_result or {}).get("winner")
                        is_win = float(
                            (args.role == "attack" and winner == "attacker")
                            or (args.role == "defense" and winner == "defender")
                        )
                        recent_wins.append(is_win)
                        ep_kills, ep_planted, ep_defused, reason = _episode_metrics(
                            args.role, worker.last_result or {}
                        )
                        recent_kills.append(ep_kills)
                        recent_plants.append(ep_planted)
                        recent_defuses.append(ep_defused)

                        if (
                            args.save_every > 0
                            and snapshots_dir is not None
                            and episodes_completed % args.save_every == 0
                        ):
                            snap_path = snapshots_dir / f"{args.role}_ep{episodes_completed:05d}.safetensors"
                            safetensors_save(policy_net.state_dict(), str(snap_path))

                        if episodes_completed % args.log_interval == 0:
                            _log_progress(
                                episodes_completed,
                                worker.episode_reward,
                                worker.opponent_pool.loaded_checkpoint_count,
                                worker_count,
                                ep_kills,
                                ep_planted,
                                ep_defused,
                                reason,
                            )

                        if episodes_started < args.episodes:
                            _start_worker_episode(worker, episodes_started, args)
                            episodes_started += 1
                        else:
                            worker.active = False

    out_path = Path(args.output or f"{args.role}.safetensors")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save(policy_net.state_dict(), str(out_path))
    print(f"saved final weights to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOH2026 Rainbow-lite DQN trainer")

    parser.add_argument("--role", choices=["attack", "defense"], required=True)
    parser.add_argument("--episodes", type=int, default=12000)
    parser.add_argument("--output", default=None)
    parser.add_argument("--init-model", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--num-workers",
        type=int,
        default=1,
        help="number of parallel rollout worker threads used for sampling",
    )

    parser.add_argument("--map", dest="map_file", default=None)
    parser.add_argument("--maps-dir", default=None)

    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--batch-size", type=int, default=192)
    parser.add_argument("--buffer-capacity", type=int, default=120000)
    parser.add_argument("--grad-clip", type=float, default=10.0)

    parser.add_argument("--n-step", type=int, default=3)
    parser.add_argument("--per-alpha", type=float, default=0.6)
    parser.add_argument("--per-beta-start", type=float, default=0.4)
    parser.add_argument("--per-beta-frames", type=int, default=300000)

    parser.add_argument("--epsilon-start", type=float, default=1.0)
    parser.add_argument("--epsilon-min", type=float, default=0.05)
    parser.add_argument("--epsilon-decay", type=float, default=0.99995)

    parser.add_argument("--target-update-interval", type=int, default=500)
    parser.add_argument("--reward-clip", type=float, default=0.0)

    parser.add_argument("--opponent-dir", default=None)
    parser.add_argument("--opponent-scripted-prob", type=float, default=0.4)
    parser.add_argument("--opponent-refresh-interval", type=int, default=200)
    parser.add_argument("--max-opponent-models", type=int, default=8)

    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--snapshots-dir", default=None)
    parser.add_argument("--log-interval", type=int, default=1)
    parser.add_argument("--train-every", type=int, default=2)

    args = parser.parse_args()
    if not args.map_file and not args.maps_dir:
        parser.error("Must pass --map or --maps-dir")
    if args.num_workers < 1:
        parser.error("--num-workers must be >= 1")
    if args.train_every < 1:
        parser.error("--train-every must be >= 1")
    return args


if __name__ == "__main__":
    train(parse_args())
