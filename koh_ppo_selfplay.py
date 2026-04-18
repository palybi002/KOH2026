#!/usr/bin/env python3
"""
PPO self-play trainer for KOH2026 with fixed submission architecture compatibility.

- Actor uses the fixed DQN network shape (77 -> 256 -> 256 -> 18).
- Critic is separate and only used for training.
- Saved .safetensors contains actor weights only for platform submission.
"""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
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


def _player_action_mask_np(obs: np.ndarray, player_idx: int) -> np.ndarray:
    start = player_idx * PLAYER_OBS_DIM + 25
    return (obs[start : start + ACTION_COUNT] > 0.5).astype(np.bool_)


def _player_action_mask_t(obs_t: torch.Tensor, player_idx: int) -> torch.Tensor:
    start = player_idx * PLAYER_OBS_DIM + 25
    return obs_t[:, start : start + ACTION_COUNT] > 0.5


def _masked_categorical(logits: torch.Tensor, mask: torch.Tensor) -> torch.distributions.Categorical:
    masked_logits = logits.masked_fill(~mask, -1e9)
    return torch.distributions.Categorical(logits=masked_logits)


def _default_scripted_enemy(role: ROLE):
    return ScriptedDefensePolicy() if role == "attack" else ScriptedAttackPolicy()


class FrozenDQNPolicy:
    def __init__(self, checkpoint_path: Path, device: torch.device):
        self.path = checkpoint_path
        self.device = device
        self.model = DQN().to(device)
        state_dict = safetensors_load(str(checkpoint_path))
        self.model.load_state_dict(state_dict, strict=True)
        self.model.eval()

    def choose_action(self, observation: np.ndarray) -> tuple[int, int]:
        with torch.no_grad():
            state_t = torch.as_tensor(observation, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits = self.model(state_t)[0]

        if player_alive(observation, 0):
            mask0 = _player_action_mask_np(observation, 0)
            valid0 = np.flatnonzero(mask0)
            if valid0.size == 0:
                a1 = ACTION_STAY
            else:
                logits0 = logits[:ACTION_COUNT]
                mask0_t = torch.as_tensor(mask0, dtype=torch.bool, device=self.device)
                a1 = int(logits0.masked_fill(~mask0_t, -1e9).argmax().item())
        else:
            a1 = ACTION_STAY

        if player_alive(observation, 1):
            mask1 = _player_action_mask_np(observation, 1)
            valid1 = np.flatnonzero(mask1)
            if valid1.size == 0:
                a2 = ACTION_STAY
            else:
                logits1 = logits[ACTION_COUNT:]
                mask1_t = torch.as_tensor(mask1, dtype=torch.bool, device=self.device)
                a2 = int(logits1.masked_fill(~mask1_t, -1e9).argmax().item())
        else:
            a2 = ACTION_STAY

        return a1, a2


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


class PPOActorCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = DQN(input_dim=OBSERVATION_DIM, output_dim=ACTION_COUNT * 2)
        self.critic = nn.Sequential(
            nn.Linear(OBSERVATION_DIM, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(x), self.critic(x).squeeze(1)


@dataclass
class Transition:
    state: np.ndarray
    action_p1: int
    action_p2: int
    logprob: float
    value: float
    reward: float
    done: float


@dataclass
class EpisodeRollout:
    transitions: list[Transition]
    episode_reward: float
    winner: str
    reason: str


def select_actions_and_value(
    model: PPOActorCritic,
    state: np.ndarray,
    device: torch.device,
) -> tuple[int, int, float, float]:
    with torch.no_grad():
        state_t = torch.as_tensor(state, dtype=torch.float32, device=device).unsqueeze(0)
        logits, value = model(state_t)
        logits = logits[0]
        value_f = float(value.item())

    if player_alive(state, 0):
        mask0 = _player_action_mask_np(state, 0)
        valid0 = np.flatnonzero(mask0)
        if valid0.size == 0:
            a1 = ACTION_STAY
            logp1 = 0.0
        else:
            dist0 = _masked_categorical(
                logits[:ACTION_COUNT],
                torch.as_tensor(mask0, dtype=torch.bool, device=device),
            )
            a1_t = dist0.sample()
            a1 = int(a1_t.item())
            logp1 = float(dist0.log_prob(a1_t).item())
    else:
        a1 = ACTION_STAY
        logp1 = 0.0

    if player_alive(state, 1):
        mask1 = _player_action_mask_np(state, 1)
        valid1 = np.flatnonzero(mask1)
        if valid1.size == 0:
            a2 = ACTION_STAY
            logp2 = 0.0
        else:
            dist1 = _masked_categorical(
                logits[ACTION_COUNT:],
                torch.as_tensor(mask1, dtype=torch.bool, device=device),
            )
            a2_t = dist1.sample()
            a2 = int(a2_t.item())
            logp2 = float(dist1.log_prob(a2_t).item())
    else:
        a2 = ACTION_STAY
        logp2 = 0.0

    return a1, a2, (logp1 + logp2), value_f


def rollout_episode(
    model: PPOActorCritic,
    env: KOHTeamEnv,
    opponent_pool: OpponentPoolPolicy,
    device: torch.device,
    reward_clip: float,
    opponent_refresh_interval: int,
    episode_id: int,
) -> EpisodeRollout:
    if episode_id % opponent_refresh_interval == 0:
        opponent_pool.refresh()
    opponent_pool.on_episode_start()

    env.enemy_policy = opponent_pool
    state = env.reset()
    done = False

    trajectory: list[Transition] = []
    episode_reward = 0.0
    last_result: dict = {}

    while not done:
        action_p1, action_p2, logprob, value = select_actions_and_value(model, state, device)
        next_state, reward, done, result = env.step(action_p1, action_p2)
        last_result = result

        if reward_clip > 0.0:
            reward = float(np.clip(reward, -reward_clip, reward_clip))

        trajectory.append(
            Transition(
                state=np.asarray(state, dtype=np.float32),
                action_p1=action_p1,
                action_p2=action_p2,
                logprob=logprob,
                value=value,
                reward=float(reward),
                done=float(done),
            )
        )

        episode_reward += float(reward)
        state = next_state

    return EpisodeRollout(
        transitions=trajectory,
        episode_reward=episode_reward,
        winner=str(last_result.get("winner", "unknown")),
        reason=str(last_result.get("reason", "unknown")),
    )


def compute_gae(
    episodes: list[EpisodeRollout],
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    states: list[np.ndarray] = []
    actions_p1: list[int] = []
    actions_p2: list[int] = []
    old_logprobs: list[float] = []
    advantages: list[float] = []
    returns: list[float] = []

    for ep in episodes:
        rewards = [t.reward for t in ep.transitions]
        values = [t.value for t in ep.transitions]
        dones = [t.done for t in ep.transitions]

        ep_adv = [0.0] * len(ep.transitions)
        gae = 0.0
        next_value = 0.0

        for i in range(len(ep.transitions) - 1, -1, -1):
            mask = 1.0 - dones[i]
            delta = rewards[i] + gamma * next_value * mask - values[i]
            gae = delta + gamma * gae_lambda * mask * gae
            ep_adv[i] = gae
            next_value = values[i]

        ep_ret = [ep_adv[i] + values[i] for i in range(len(ep_adv))]

        for tr, adv, ret in zip(ep.transitions, ep_adv, ep_ret):
            states.append(tr.state)
            actions_p1.append(tr.action_p1)
            actions_p2.append(tr.action_p2)
            old_logprobs.append(tr.logprob)
            advantages.append(adv)
            returns.append(ret)

    adv_np = np.asarray(advantages, dtype=np.float32)
    adv_np = (adv_np - adv_np.mean()) / (adv_np.std() + 1e-8)

    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions_p1, dtype=np.int64),
        np.asarray(actions_p2, dtype=np.int64),
        np.asarray(old_logprobs, dtype=np.float32),
        adv_np,
        np.asarray(returns, dtype=np.float32),
    )


def ppo_update(
    model: PPOActorCritic,
    optimizer: optim.Optimizer,
    batch: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    clip_ratio: float,
    entropy_coef: float,
    value_coef: float,
    train_epochs: int,
    minibatch_size: int,
    grad_clip: float,
) -> float:
    states, actions_p1, actions_p2, old_logprobs, advantages, returns = batch

    s_t = torch.as_tensor(states, dtype=torch.float32, device=device)
    a1_t = torch.as_tensor(actions_p1, dtype=torch.int64, device=device)
    a2_t = torch.as_tensor(actions_p2, dtype=torch.int64, device=device)
    old_logp_t = torch.as_tensor(old_logprobs, dtype=torch.float32, device=device)
    adv_t = torch.as_tensor(advantages, dtype=torch.float32, device=device)
    ret_t = torch.as_tensor(returns, dtype=torch.float32, device=device)

    n = s_t.size(0)
    if n == 0:
        return 0.0

    total_loss = 0.0
    updates = 0

    for _ in range(train_epochs):
        perm = torch.randperm(n, device=device)
        for start in range(0, n, minibatch_size):
            idx = perm[start : start + minibatch_size]
            mb_s = s_t[idx]
            mb_a1 = a1_t[idx]
            mb_a2 = a2_t[idx]
            mb_old_logp = old_logp_t[idx]
            mb_adv = adv_t[idx]
            mb_ret = ret_t[idx]

            logits, values = model(mb_s)

            p1_alive = mb_s[:, 0] > 0.5
            p2_alive = mb_s[:, PLAYER_OBS_DIM] > 0.5

            mask1 = _player_action_mask_t(mb_s, 0)
            mask2 = _player_action_mask_t(mb_s, 1)

            dist1 = _masked_categorical(logits[:, :ACTION_COUNT], mask1)
            dist2 = _masked_categorical(logits[:, ACTION_COUNT:], mask2)

            logp1 = dist1.log_prob(mb_a1) * p1_alive.float()
            logp2 = dist2.log_prob(mb_a2) * p2_alive.float()
            logp = logp1 + logp2

            ratio = torch.exp(logp - mb_old_logp)
            surr1 = ratio * mb_adv
            surr2 = torch.clamp(ratio, 1.0 - clip_ratio, 1.0 + clip_ratio) * mb_adv
            policy_loss = -torch.min(surr1, surr2).mean()

            value_loss = 0.5 * (values - mb_ret).pow(2).mean()

            ent1 = dist1.entropy() * p1_alive.float()
            ent2 = dist2.entropy() * p2_alive.float()
            entropy = (ent1 + ent2).mean()

            loss = policy_loss + value_coef * value_loss - entropy_coef * entropy

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            total_loss += float(loss.item())
            updates += 1

    return total_loss / max(1, updates)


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

    model = PPOActorCritic().to(device)
    if args.init_model:
        init_path = Path(args.init_model)
        if not init_path.exists():
            raise FileNotFoundError(f"init model not found: {init_path}")
        actor_state = safetensors_load(str(init_path))
        model.actor.load_state_dict(actor_state, strict=True)

    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    worker_count = max(1, min(args.num_workers, args.episodes))
    workers: list[tuple[KOHTeamEnv, OpponentPoolPolicy]] = []
    for worker_idx in range(worker_count):
        worker_seed = args.seed + 100_003 * (worker_idx + 1)
        env = KOHTeamEnv(role=args.role, seed=worker_seed, map_pool=map_pool)
        pool = OpponentPoolPolicy(
            scripted_policy=_default_scripted_enemy(args.role),
            rng=np.random.default_rng(worker_seed + 12345),
            checkpoint_dir=Path(args.opponent_dir) if args.opponent_dir else None,
            scripted_prob=args.opponent_scripted_prob,
            max_models=args.max_opponent_models,
            device=torch.device("cpu"),
        )
        workers.append((env, pool))

    snapshots_dir = Path(args.snapshots_dir) if args.snapshots_dir else None
    if snapshots_dir is not None:
        snapshots_dir.mkdir(parents=True, exist_ok=True)

    episodes_completed = 0
    losses: list[float] = []
    recent_rewards: list[float] = []
    recent_wins: list[float] = []

    iter_idx = 0
    while episodes_completed < args.episodes:
        iter_idx += 1
        rollout_batch: list[EpisodeRollout] = []

        to_run = min(worker_count, args.episodes - episodes_completed)
        with ThreadPoolExecutor(max_workers=to_run) as executor:
            future_map = {}
            for i in range(to_run):
                env, pool = workers[i]
                fut = executor.submit(
                    rollout_episode,
                    model,
                    env,
                    pool,
                    device,
                    args.reward_clip,
                    args.opponent_refresh_interval,
                    episodes_completed + i,
                )
                future_map[fut] = i

            for fut in as_completed(future_map):
                ep = fut.result()
                rollout_batch.append(ep)

        episodes_completed += len(rollout_batch)

        for ep in rollout_batch:
            recent_rewards.append(ep.episode_reward)
            if len(recent_rewards) > 50:
                recent_rewards.pop(0)

            win = float(
                (args.role == "attack" and ep.winner == "attacker")
                or (args.role == "defense" and ep.winner == "defender")
            )
            recent_wins.append(win)
            if len(recent_wins) > 100:
                recent_wins.pop(0)

        batch = compute_gae(rollout_batch, gamma=args.gamma, gae_lambda=args.gae_lambda)
        loss = ppo_update(
            model=model,
            optimizer=optimizer,
            batch=batch,
            device=device,
            clip_ratio=args.clip_ratio,
            entropy_coef=args.entropy_coef,
            value_coef=args.value_coef,
            train_epochs=args.train_epochs,
            minibatch_size=args.minibatch_size,
            grad_clip=args.grad_clip,
        )
        losses.append(loss)
        if len(losses) > 200:
            losses.pop(0)

        avg50 = float(np.mean(recent_rewards)) if recent_rewards else 0.0
        win100 = float(np.mean(recent_wins)) if recent_wins else 0.0
        avg_loss = float(np.mean(losses)) if losses else 0.0

        last_reason = rollout_batch[-1].reason if rollout_batch else "unknown"
        print(
            f"iter={iter_idx:4d} ep={episodes_completed:5d}/{args.episodes:5d} "
            f"avg50={avg50:8.2f} win100={win100:6.3f} loss={avg_loss:8.5f} "
            f"opp_ckpt={len(workers[0][1]._frozen_policies)} workers={worker_count} reason={last_reason}"
        )

        if snapshots_dir is not None and args.save_every > 0 and iter_idx % args.save_every == 0:
            snap_path = snapshots_dir / f"{args.role}_iter{iter_idx:05d}.safetensors"
            safetensors_save(model.actor.state_dict(), str(snap_path))

    out_path = Path(args.output or f"{args.role}.safetensors")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save(model.actor.state_dict(), str(out_path))
    print(f"saved final weights to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="KOH2026 PPO self-play trainer")

    parser.add_argument("--role", choices=["attack", "defense"], required=True)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--output", default=None)
    parser.add_argument("--init-model", default=None)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)

    parser.add_argument("--map", dest="map_file", default=None)
    parser.add_argument("--maps-dir", default=None)

    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-ratio", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--train-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=256)
    parser.add_argument("--grad-clip", type=float, default=1.0)

    parser.add_argument("--reward-clip", type=float, default=0.0)

    parser.add_argument("--opponent-dir", default=None)
    parser.add_argument("--opponent-scripted-prob", type=float, default=0.35)
    parser.add_argument("--opponent-refresh-interval", type=int, default=100)
    parser.add_argument("--max-opponent-models", type=int, default=8)

    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--snapshots-dir", default=None)

    args = parser.parse_args()
    if not args.map_file and not args.maps_dir:
        parser.error("Must pass --map or --maps-dir")
    if args.num_workers < 1:
        parser.error("--num-workers must be >= 1")
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if args.train_epochs < 1:
        parser.error("--train-epochs must be >= 1")
    if args.minibatch_size < 1:
        parser.error("--minibatch-size must be >= 1")
    return args


if __name__ == "__main__":
    train(parse_args())
