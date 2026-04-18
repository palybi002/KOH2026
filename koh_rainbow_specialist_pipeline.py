#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List

import torch
from safetensors.torch import load_file as safetensors_load
from safetensors.torch import save_file as safetensors_save


def run_cmd(cmd: List[str], cwd: Path, env: Dict[str, str]) -> None:
    print("[run]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)


def avg_models(paths: List[Path], out_path: Path) -> None:
    if not paths:
        raise ValueError("no model paths provided for averaging")

    states = [safetensors_load(str(p)) for p in paths]
    keys = set(states[0].keys())
    for s in states[1:]:
        if set(s.keys()) != keys:
            raise ValueError("state dict keys mismatch among specialist models")

    merged = {}
    for k in keys:
        tensors = [s[k].float() for s in states]
        merged[k] = torch.stack(tensors, dim=0).mean(dim=0).to(states[0][k].dtype)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    safetensors_save(merged, str(out_path))
    print(f"[soup] saved {out_path}")


def list_maps(maps_dir: Path) -> List[Path]:
    maps = sorted(maps_dir.glob("*.txt"))
    if not maps:
        raise FileNotFoundError(f"no .txt maps found in {maps_dir}")
    return maps


def train_specialists(
    project_dir: Path,
    python_bin: str,
    maps: List[Path],
    role: str,
    episodes: int,
    workers: int,
    seed_base: int,
    out_dir: Path,
    env: Dict[str, str],
) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_paths: List[Path] = []

    for idx, mp in enumerate(maps):
        out_path = out_dir / f"{role}_{mp.stem}.safetensors"
        cmd = [
            python_bin,
            "koh_rainbow_selfplay.py",
            "--role",
            role,
            "--map",
            str(mp),
            "--episodes",
            str(episodes),
            "--num-workers",
            str(workers),
            "--seed",
            str(seed_base + idx),
            "--opponent-scripted-prob",
            "1.0",
            "--output",
            str(out_path),
        ]
        run_cmd(cmd, cwd=project_dir, env=env)
        out_paths.append(out_path)

    return out_paths


def train_unified_cycle(
    project_dir: Path,
    python_bin: str,
    role: str,
    maps_dir: Path,
    episodes: int,
    workers: int,
    seed: int,
    init_model: Path,
    opponent_dir: Path,
    output_model: Path,
    env: Dict[str, str],
) -> None:
    cmd = [
        python_bin,
        "koh_rainbow_selfplay.py",
        "--role",
        role,
        "--maps-dir",
        str(maps_dir),
        "--episodes",
        str(episodes),
        "--num-workers",
        str(workers),
        "--seed",
        str(seed),
        "--init-model",
        str(init_model),
        "--opponent-dir",
        str(opponent_dir),
        "--opponent-scripted-prob",
        "0.25",
        "--output",
        str(output_model),
    ]
    run_cmd(cmd, cwd=project_dir, env=env)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Rainbow specialist -> soup -> unified crossplay pipeline"
    )
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--python-bin", default="python")
    parser.add_argument("--maps-dir", default="map")
    parser.add_argument("--aug-maps-dir", default="map_aug")
    parser.add_argument("--num-workers", type=int, default=8)

    parser.add_argument("--specialist-episodes", type=int, default=1500)
    parser.add_argument("--unified-episodes", type=int, default=4000)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--use-aug-maps",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="use augmented map pool for unified-stage training; disable to use only original maps",
    )

    parser.add_argument("--skip-specialists", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    project_dir = Path(args.project_dir).resolve()
    python_bin = args.python_bin

    maps_dir = (project_dir / args.maps_dir).resolve()
    aug_maps_dir = (project_dir / args.aug_maps_dir).resolve()

    if not (project_dir / "koh_env.py").exists():
        raise FileNotFoundError(
            f"missing koh_env.py in {project_dir}; download from platform first"
        )

    env = os.environ.copy()
    env.update({
        "PYTHON_BIN": python_bin,
        "NUM_WORKERS": str(max(1, args.num_workers)),
    })

    if args.use_aug_maps:
        # Ensure map_aug exists for unified-stage generalization.
        run_cmd(
            [python_bin, "augment_maps.py", "--input-dir", str(maps_dir), "--output-dir", str(aug_maps_dir)],
            cwd=project_dir,
            env=env,
        )
        unified_maps_dir = aug_maps_dir
    else:
        unified_maps_dir = maps_dir

    maps = list_maps(maps_dir)

    specialists_attack_dir = project_dir / "runs" / "specialists" / "attack"
    specialists_defense_dir = project_dir / "runs" / "specialists" / "defense"

    if not args.skip_specialists:
        attack_specialists = train_specialists(
            project_dir=project_dir,
            python_bin=python_bin,
            maps=maps,
            role="attack",
            episodes=args.specialist_episodes,
            workers=args.num_workers,
            seed_base=args.seed + 1000,
            out_dir=specialists_attack_dir,
            env=env,
        )
        defense_specialists = train_specialists(
            project_dir=project_dir,
            python_bin=python_bin,
            maps=maps,
            role="defense",
            episodes=args.specialist_episodes,
            workers=args.num_workers,
            seed_base=args.seed + 2000,
            out_dir=specialists_defense_dir,
            env=env,
        )
    else:
        attack_specialists = sorted(specialists_attack_dir.glob("*.safetensors"))
        defense_specialists = sorted(specialists_defense_dir.glob("*.safetensors"))
        if not attack_specialists or not defense_specialists:
            raise FileNotFoundError(
                "--skip-specialists set but specialist models not found in runs/specialists/*"
            )

    soup_dir = project_dir / "runs" / "soups"
    attack_soup = soup_dir / "attack_soup.safetensors"
    defense_soup = soup_dir / "defense_soup.safetensors"
    avg_models(attack_specialists, attack_soup)
    avg_models(defense_specialists, defense_soup)

    pool_attack = project_dir / "runs" / "pool_attack"
    pool_defense = project_dir / "runs" / "pool_defense"
    pool_attack.mkdir(parents=True, exist_ok=True)
    pool_defense.mkdir(parents=True, exist_ok=True)

    # Seed pools with soups so both sides have initial opponents.
    seed_attack = pool_attack / "attack_cycle0.safetensors"
    seed_defense = pool_defense / "defense_cycle0.safetensors"
    shutil.copy2(attack_soup, seed_attack)
    shutil.copy2(defense_soup, seed_defense)

    attack_init = seed_attack
    defense_init = seed_defense

    for cycle in range(1, args.cycles + 1):
        attack_out = pool_attack / f"attack_cycle{cycle}.safetensors"
        train_unified_cycle(
            project_dir=project_dir,
            python_bin=python_bin,
            role="attack",
            maps_dir=unified_maps_dir,
            episodes=args.unified_episodes,
            workers=args.num_workers,
            seed=args.seed + 3000 + cycle,
            init_model=attack_init,
            opponent_dir=pool_defense,
            output_model=attack_out,
            env=env,
        )

        defense_out = pool_defense / f"defense_cycle{cycle}.safetensors"
        train_unified_cycle(
            project_dir=project_dir,
            python_bin=python_bin,
            role="defense",
            maps_dir=unified_maps_dir,
            episodes=args.unified_episodes,
            workers=args.num_workers,
            seed=args.seed + 4000 + cycle,
            init_model=defense_init,
            opponent_dir=pool_attack,
            output_model=defense_out,
            env=env,
        )

        attack_init = attack_out
        defense_init = defense_out

    final_dir = project_dir / "runs" / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(attack_init, final_dir / "attack_final.safetensors")
    shutil.copy2(defense_init, final_dir / "defense_final.safetensors")

    print("[done] final models:")
    print(final_dir / "attack_final.safetensors")
    print(final_dir / "defense_final.safetensors")


if __name__ == "__main__":
    main()
