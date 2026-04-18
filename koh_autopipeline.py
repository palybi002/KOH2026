#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional
from urllib import error, parse, request


class APIError(RuntimeError):
    pass


def _ensure_list(data: Any) -> List[Dict[str, Any]]:
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        for key in ("items", "results", "matches", "rows"):
            value = data.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
    return []


def _safe_filename(name: str, default_stem: str, suffix: str) -> str:
    stem = (name or "").strip()
    if not stem:
        stem = default_stem
    stem = stem.replace(" ", "_")
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    stem = stem.strip("._-") or default_stem
    if not stem.endswith(suffix):
        stem = f"{stem}{suffix}"
    return stem


def _read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _write_json(path: Path, data: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _build_multipart(fields: Dict[str, str], file_field: str, file_path: Path) -> tuple[bytes, str]:
    boundary = f"----KOHBoundary{uuid.uuid4().hex}"
    body = bytearray()

    for key, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode("utf-8"))
        body.extend(f'Content-Disposition: form-data; name="{key}"\r\n\r\n'.encode("utf-8"))
        body.extend(str(value).encode("utf-8"))
        body.extend(b"\r\n")

    mime_type = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    file_bytes = file_path.read_bytes()

    body.extend(f"--{boundary}\r\n".encode("utf-8"))
    body.extend(
        f'Content-Disposition: form-data; name="{file_field}"; filename="{file_path.name}"\r\n'.encode(
            "utf-8"
        )
    )
    body.extend(f"Content-Type: {mime_type}\r\n\r\n".encode("utf-8"))
    body.extend(file_bytes)
    body.extend(b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode("utf-8"))

    return bytes(body), f"multipart/form-data; boundary={boundary}"


class KOHClient:
    def __init__(self, base_url: str, token: str = "", timeout: int = 30):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _url(self, path: str) -> str:
        return parse.urljoin(f"{self.base_url}/", path.lstrip("/"))

    def _request_json(
        self,
        method: str,
        path: str,
        *,
        json_body: Optional[Dict[str, Any]] = None,
        headers: Optional[Dict[str, str]] = None,
        auth: bool = False,
    ) -> Any:
        req_headers = {"Accept": "application/json"}
        if headers:
            req_headers.update(headers)

        data = None
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")

        if auth:
            if not self.token:
                raise APIError("missing auth token")
            req_headers["Authorization"] = f"Bearer {self.token}"

        req = request.Request(self._url(path), data=data, method=method, headers=req_headers)

        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except error.HTTPError as exc:
            raw = exc.read()
            detail = f"HTTP {exc.code}"
            try:
                payload = json.loads(raw.decode("utf-8", "ignore"))
                if isinstance(payload, dict):
                    detail = str(payload.get("detail") or payload.get("message") or detail)
            except Exception:
                pass
            raise APIError(detail) from exc

        try:
            payload = json.loads(raw.decode("utf-8", "ignore"))
        except Exception as exc:
            raise APIError("invalid JSON response") from exc

        if not isinstance(payload, dict):
            raise APIError("unexpected response envelope")
        if not payload.get("ok", False):
            raise APIError(str(payload.get("detail") or payload.get("message") or "api error"))
        return payload.get("data")

    def _request_bytes(self, method: str, path: str, *, auth: bool = False) -> bytes:
        req_headers: Dict[str, str] = {}
        if auth:
            if not self.token:
                raise APIError("missing auth token")
            req_headers["Authorization"] = f"Bearer {self.token}"
        req = request.Request(self._url(path), method=method, headers=req_headers)
        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except error.HTTPError as exc:
            raw = exc.read()
            detail = f"HTTP {exc.code}"
            try:
                payload = json.loads(raw.decode("utf-8", "ignore"))
                if isinstance(payload, dict):
                    detail = str(payload.get("detail") or payload.get("message") or detail)
            except Exception:
                pass
            raise APIError(detail) from exc

    def login(self, username: str, password: str) -> str:
        data = self._request_json(
            "POST",
            "/api/auth/login",
            json_body={"username": username, "password": password},
            auth=False,
        )
        token = ""
        if isinstance(data, str):
            token = data
        elif isinstance(data, dict):
            token = str(data.get("token") or data.get("access_token") or "")
        if not token:
            raise APIError("login success but token missing in response")
        self.token = token
        return token

    def get_status(self) -> Dict[str, Any]:
        data = self._request_json("GET", "/api/status")
        return data if isinstance(data, dict) else {}

    def get_rounds(self, limit: int = 80) -> List[Dict[str, Any]]:
        return _ensure_list(self._request_json("GET", f"/api/rounds?limit={max(1, min(limit, 200))}"))

    def get_round_maps(self, round_id: int) -> List[Dict[str, Any]]:
        return _ensure_list(self._request_json("GET", f"/api/rounds/{round_id}/maps"))

    def download_round_map(self, round_id: int, map_id: Any) -> bytes:
        return self._request_bytes("GET", f"/api/rounds/{round_id}/maps/{map_id}/download", auth=True)

    def get_round_matches(self, round_id: int) -> List[Dict[str, Any]]:
        return _ensure_list(self._request_json("GET", f"/api/rounds/{round_id}/matches"))

    def get_match_replay(self, match_id: Any) -> Any:
        return self._request_json("GET", f"/api/matches/{match_id}/replay")

    def upload_submission(self, role: str, model_path: Path) -> Any:
        if role not in {"attack", "defense"}:
            raise APIError(f"invalid role: {role}")
        if not model_path.exists():
            raise APIError(f"model file not found: {model_path}")
        if not self.token:
            raise APIError("missing auth token")

        body, content_type = _build_multipart({"role": role}, "file", model_path)
        req = request.Request(
            self._url("/api/submissions"),
            data=body,
            method="POST",
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": content_type,
                "Accept": "application/json",
            },
        )
        try:
            with request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read()
        except error.HTTPError as exc:
            raw = exc.read()
            detail = f"HTTP {exc.code}"
            try:
                payload = json.loads(raw.decode("utf-8", "ignore"))
                if isinstance(payload, dict):
                    detail = str(payload.get("detail") or payload.get("message") or detail)
            except Exception:
                pass
            raise APIError(detail) from exc

        payload = json.loads(raw.decode("utf-8", "ignore"))
        if not isinstance(payload, dict) or not payload.get("ok", False):
            raise APIError(str(payload.get("detail") or "upload failed"))
        return payload.get("data")


def resolve_round_id(client: KOHClient, explicit_round_id: Optional[int]) -> int:
    if explicit_round_id is not None:
        return explicit_round_id

    status = client.get_status()
    round_id = status.get("current_round_id")
    if isinstance(round_id, int):
        return round_id

    rounds = client.get_rounds(limit=1)
    if rounds:
        rid = rounds[0].get("id")
        if isinstance(rid, int):
            return rid
    raise APIError("cannot resolve current round id")


def sync_round_data(
    client: KOHClient,
    round_id: int,
    project_dir: Path,
    state: Dict[str, Any],
    fetch_replays: bool,
) -> Dict[str, int]:
    map_dir = project_dir / "map"
    map_dir.mkdir(parents=True, exist_ok=True)

    data_root = project_dir / "auto_data" / f"round_{round_id}"
    matches_dir = data_root / "matches"
    replays_dir = data_root / "replays"
    matches_dir.mkdir(parents=True, exist_ok=True)
    if fetch_replays:
        replays_dir.mkdir(parents=True, exist_ok=True)

    seen_ids = set(str(x) for x in state.get("seen_match_ids", []))

    downloaded_maps = 0
    maps = client.get_round_maps(round_id)
    for idx, map_item in enumerate(maps, start=1):
        map_id = map_item.get("id")
        if map_id is None:
            continue
        map_name = str(map_item.get("name") or map_item.get("filename") or f"round{round_id}_map{idx}")
        filename = _safe_filename(map_name, f"round{round_id}_map{idx}", ".txt")
        out_path = map_dir / filename
        if out_path.exists():
            continue
        raw = client.download_round_map(round_id, map_id)
        out_path.write_bytes(raw)
        downloaded_maps += 1

    new_matches = 0
    downloaded_replays = 0
    matches = client.get_round_matches(round_id)
    for item in matches:
        mid = item.get("id") or item.get("match_id") or item.get("uuid")
        if mid is None:
            continue
        mid_s = str(mid)

        match_path = matches_dir / f"{mid_s}.json"
        match_path.write_text(json.dumps(item, ensure_ascii=False, indent=2), encoding="utf-8")

        is_new = mid_s not in seen_ids
        if is_new:
            new_matches += 1
            seen_ids.add(mid_s)

        if fetch_replays and is_new:
            replay_data = client.get_match_replay(mid_s)
            replay_path = replays_dir / f"{mid_s}.json"
            replay_path.write_text(json.dumps(replay_data, ensure_ascii=False, indent=2), encoding="utf-8")
            downloaded_replays += 1

    state["seen_match_ids"] = sorted(seen_ids)
    state["last_round_id"] = round_id

    return {
        "maps_downloaded": downloaded_maps,
        "matches_total": len(matches),
        "matches_new": new_matches,
        "replays_downloaded": downloaded_replays,
    }


def _normalize_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def _extract_match_map_name(match_item: Dict[str, Any]) -> str:
    direct_keys = (
        "map",
        "map_name",
        "mapName",
        "round_map",
        "round_map_name",
        "map_filename",
    )
    for key in direct_keys:
        value = match_item.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
        if isinstance(value, dict):
            for sub_key in ("name", "map_name", "filename"):
                sub = value.get(sub_key)
                if isinstance(sub, str) and sub.strip():
                    return sub.strip()
    return ""


def _extract_winner_role(match_item: Dict[str, Any]) -> Optional[str]:
    candidates: list[Any] = [
        match_item.get("winner"),
        match_item.get("winner_role"),
        match_item.get("winnerRole"),
        match_item.get("winning_role"),
        match_item.get("winningRole"),
        match_item.get("winner_side"),
        match_item.get("winnerSide"),
        match_item.get("winner_team"),
        match_item.get("winnerTeam"),
    ]
    result_obj = match_item.get("result")
    if isinstance(result_obj, dict):
        candidates.extend(
            [
                result_obj.get("winner"),
                result_obj.get("winner_role"),
                result_obj.get("winnerRole"),
            ]
        )

    for value in candidates:
        if not isinstance(value, str):
            continue
        token = value.strip().lower()
        if token in {"attack", "attacker", "t", "terrorist", "offense", "offensive"}:
            return "attack"
        if token in {"defense", "defender", "ct", "counter", "counterterrorist", "defensive"}:
            return "defense"
    return None


def _build_weighted_map_dirs(
    project_dir: Path,
    round_id: int,
    win_reuse_factor: int,
) -> tuple[Path, Path]:
    map_dir = project_dir / "map"
    maps = sorted(map_dir.glob("*.txt"))
    if not maps:
        raise RuntimeError(f"no maps found in {map_dir}")

    normalized_to_stem: Dict[str, str] = {}
    stem_to_path: Dict[str, Path] = {}
    for mp in maps:
        stem_to_path[mp.stem] = mp
        normalized_to_stem[_normalize_name(mp.stem)] = mp.stem

    wins_by_role: Dict[str, Dict[str, int]] = {
        "attack": defaultdict(int),
        "defense": defaultdict(int),
    }

    matches_dir = project_dir / "auto_data" / f"round_{round_id}" / "matches"
    if matches_dir.exists():
        for match_file in sorted(matches_dir.glob("*.json")):
            try:
                payload = json.loads(match_file.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(payload, dict):
                continue

            winner_role = _extract_winner_role(payload)
            if winner_role is None:
                continue

            map_name = _extract_match_map_name(payload)
            stem = ""
            if map_name:
                norm = _normalize_name(Path(map_name).stem)
                stem = normalized_to_stem.get(norm, "")
                if not stem:
                    for known_norm, known_stem in normalized_to_stem.items():
                        if known_norm and known_norm in norm:
                            stem = known_stem
                            break
            if not stem:
                continue

            wins_by_role[winner_role][stem] += 1

    weighted_root = project_dir / "auto_data" / f"round_{round_id}" / "weighted_maps"
    attack_dir = weighted_root / "attack"
    defense_dir = weighted_root / "defense"
    for out_dir in (attack_dir, defense_dir):
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

    for role, out_dir in (("attack", attack_dir), ("defense", defense_dir)):
        for stem, mp in stem_to_path.items():
            out_base = out_dir / f"{stem}__base.txt"
            shutil.copy2(mp, out_base)

            win_count = int(wins_by_role[role].get(stem, 0))
            extra = max(0, win_count * max(0, win_reuse_factor))
            extra = min(extra, 12)
            for idx in range(extra):
                out_rep = out_dir / f"{stem}__winrep{idx+1:02d}.txt"
                shutil.copy2(mp, out_rep)

    return attack_dir, defense_dir


def run_training(
    project_dir: Path,
    python_bin: str,
    num_workers: int,
    cycles: int,
    train_method: str,
    round_id: int,
    train_repeats: int,
    win_reuse_factor: int,
    episodes_per_iter: int,
    save_every_iter: int,
) -> None:
    if train_method == "ppo":
        script_path = project_dir / "train_ppo_cycle.sh"
    else:
        script_path = project_dir / "train_crossplay_cycle.sh"
    if not script_path.exists():
        raise RuntimeError(f"missing script: {script_path}")

    env = os.environ.copy()
    env["PYTHON_BIN"] = python_bin
    env["NUM_WORKERS"] = str(max(1, num_workers))
    env["TRAIN_REPEATS"] = str(max(1, train_repeats))
    env["EPISODES_PER_ITER"] = str(max(100, episodes_per_iter))
    env["SAVE_EVERY_ITER"] = str(max(1, save_every_iter))

    attack_maps_dir, defense_maps_dir = _build_weighted_map_dirs(
        project_dir=project_dir,
        round_id=round_id,
        win_reuse_factor=win_reuse_factor,
    )
    env["ATTACK_MAPS_DIR"] = str(attack_maps_dir)
    env["DEFENSE_MAPS_DIR"] = str(defense_maps_dir)

    cmd = ["bash", str(script_path), str(max(1, cycles))]
    print("[train]", " ".join(cmd), f"method={train_method}")
    subprocess.run(cmd, cwd=str(project_dir), env=env, check=True)


def upload_models(
    client: KOHClient,
    project_dir: Path,
    attack_model_path: str,
    defense_model_path: str,
) -> Dict[str, Any]:
    attack_model = Path(attack_model_path)
    defense_model = Path(defense_model_path)

    if not attack_model.is_absolute():
        attack_model = (project_dir / attack_model).resolve()
    if not defense_model.is_absolute():
        defense_model = (project_dir / defense_model).resolve()

    print(f"[upload] attack_model={attack_model}")
    print(f"[upload] defense_model={defense_model}")

    attack_res = client.upload_submission("attack", attack_model)
    defense_res = client.upload_submission("defense", defense_model)

    return {"attack": attack_res, "defense": defense_res}


def run_once(args: argparse.Namespace) -> None:
    project_dir = Path(args.project_dir).resolve()
    state_path = project_dir / args.state_file
    state = _read_json(state_path)

    token = args.token or os.getenv("KOH_TOKEN", "")
    username = args.username or os.getenv("KOH_USERNAME", "")
    password = args.password or os.getenv("KOH_PASSWORD", "")

    client = KOHClient(base_url=args.base_url, token=token, timeout=args.timeout)

    if not client.token:
        if not username or not password:
            raise RuntimeError(
                "Missing credentials. Set --token or (--username + --password) / env KOH_TOKEN or KOH_USERNAME+KOH_PASSWORD"
            )
        print("[auth] login...")
        client.login(username, password)
        print("[auth] login ok")

    round_id = resolve_round_id(client, args.round_id)
    print(f"[sync] round_id={round_id}")

    stats = sync_round_data(
        client=client,
        round_id=round_id,
        project_dir=project_dir,
        state=state,
        fetch_replays=args.fetch_replays,
    )
    print(
        "[sync] maps_downloaded={maps_downloaded} matches_total={matches_total} matches_new={matches_new} replays_downloaded={replays_downloaded}".format(
            **stats
        )
    )

    if args.train:
        run_training(
            project_dir=project_dir,
            python_bin=args.python_bin,
            num_workers=args.num_workers,
            cycles=args.cycles,
            train_method=args.train_method,
            round_id=round_id,
            train_repeats=args.train_repeats,
            win_reuse_factor=args.win_reuse_factor,
            episodes_per_iter=args.episodes_per_iter,
            save_every_iter=args.save_every_iter,
        )
    else:
        print("[train] skipped")

    if args.upload:
        upload_result = upload_models(
            client=client,
            project_dir=project_dir,
            attack_model_path=args.attack_model,
            defense_model_path=args.defense_model,
        )
        print(f"[upload] attack={upload_result['attack']}")
        print(f"[upload] defense={upload_result['defense']}")
    else:
        print("[upload] skipped")

    _write_json(state_path, state)
    print(f"[state] saved: {state_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Auto pipeline for KOH: fetch round data -> train -> upload submissions"
    )

    parser.add_argument("--base-url", default="https://koh.asuri.club")
    parser.add_argument("--project-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--python-bin", default=sys.executable)

    parser.add_argument("--token", default="")
    parser.add_argument("--username", default="")
    parser.add_argument("--password", default="")

    parser.add_argument("--round-id", type=int, default=None)
    parser.add_argument("--cycles", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=30)
    parser.add_argument("--train-method", choices=["dqn", "ppo"], default="ppo")
    parser.add_argument("--train-repeats", type=int, default=2)
    parser.add_argument("--win-reuse-factor", type=int, default=2)
    parser.add_argument("--episodes-per-iter", type=int, default=1200)
    parser.add_argument("--save-every-iter", type=int, default=1)
    parser.add_argument(
        "--attack-model",
        default="m0feng_model/champion_attack_ft.safetensors",
        help="attack model path to upload (absolute path or relative to project-dir)",
    )
    parser.add_argument(
        "--defense-model",
        default="m0feng_model/champion_defense_ft_stage3_postplant1000.safetensors",
        help="defense model path to upload (absolute path or relative to project-dir)",
    )

    parser.add_argument("--state-file", default=".koh_auto_state.json")

    parser.add_argument(
        "--fetch-replays",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="fetch replay payload for newly discovered matches",
    )
    parser.add_argument(
        "--train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run local training after syncing data",
    )
    parser.add_argument(
        "--upload",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="upload final attack/defense models after training",
    )
    parser.add_argument(
        "--loop-minutes",
        type=float,
        default=0.0,
        help="if > 0, repeat pipeline every N minutes",
    )

    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error("--num-workers must be >= 1")
    if args.cycles < 1:
        parser.error("--cycles must be >= 1")
    if args.train_repeats < 1:
        parser.error("--train-repeats must be >= 1")
    if args.win_reuse_factor < 0:
        parser.error("--win-reuse-factor must be >= 0")
    if args.episodes_per_iter < 100:
        parser.error("--episodes-per-iter must be >= 100")
    if args.save_every_iter < 1:
        parser.error("--save-every-iter must be >= 1")
    if args.loop_minutes < 0:
        parser.error("--loop-minutes must be >= 0")
    return args


def main() -> None:
    args = parse_args()

    if args.loop_minutes <= 0:
        run_once(args)
        return

    interval = args.loop_minutes * 60.0
    print(f"[loop] start, interval={args.loop_minutes} minutes")
    while True:
        started = time.time()
        try:
            run_once(args)
        except KeyboardInterrupt:
            print("[loop] interrupted")
            raise
        except Exception as exc:
            print(f"[loop] error: {exc}")

        elapsed = time.time() - started
        sleep_s = max(0.0, interval - elapsed)
        print(f"[loop] elapsed={elapsed:.1f}s, sleep={sleep_s:.1f}s")
        time.sleep(sleep_s)


if __name__ == "__main__":
    main()
