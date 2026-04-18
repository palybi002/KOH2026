from __future__ import annotations

import argparse
from pathlib import Path


GRID_SIZE = 25
VALID = {".", "#", "A", "B", "T", "C"}


def read_map(path: Path) -> list[str]:
    lines = [line.rstrip("\n") for line in path.read_text(encoding="utf-8").splitlines()]
    if len(lines) != GRID_SIZE:
        raise ValueError(f"{path}: expected {GRID_SIZE} lines, got {len(lines)}")
    for i, line in enumerate(lines):
        if len(line) != GRID_SIZE:
            raise ValueError(f"{path}: line {i+1} must have {GRID_SIZE} chars")
        bad = [c for c in line if c not in VALID]
        if bad:
            raise ValueError(f"{path}: invalid chars {sorted(set(bad))}")
    return lines


def to_grid(lines: list[str]) -> list[list[str]]:
    return [list(row) for row in lines]


def from_grid(grid: list[list[str]]) -> list[str]:
    return ["".join(row) for row in grid]


def rot90(grid: list[list[str]]) -> list[list[str]]:
    n = len(grid)
    return [[grid[n - 1 - r][c] for r in range(n)] for c in range(n)]


def rot180(grid: list[list[str]]) -> list[list[str]]:
    return rot90(rot90(grid))


def rot270(grid: list[list[str]]) -> list[list[str]]:
    return rot90(rot180(grid))


def flip_h(grid: list[list[str]]) -> list[list[str]]:
    return [list(reversed(row)) for row in grid]


def flip_v(grid: list[list[str]]) -> list[list[str]]:
    return list(reversed(grid))


def transpose(grid: list[list[str]]) -> list[list[str]]:
    n = len(grid)
    return [[grid[r][c] for r in range(n)] for c in range(n)]


def anti_transpose(grid: list[list[str]]) -> list[list[str]]:
    return rot180(transpose(grid))


def counts_ok(lines: list[str]) -> bool:
    s = "".join(lines)
    return (
        s.count("T") == 2
        and s.count("C") == 2
        and s.count("A") == 1
        and s.count("B") == 1
    )


def write_augmented(input_dir: Path, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    transforms = {
        "id": lambda g: g,
        "r90": rot90,
        "r180": rot180,
        "r270": rot270,
        "fh": flip_h,
        "fv": flip_v,
        "tr": transpose,
        "atr": anti_transpose,
    }

    seen_maps: set[str] = set()
    generated = 0

    for path in sorted(input_dir.glob("*.txt")):
        base = path.stem
        grid = to_grid(read_map(path))
        for name, fn in transforms.items():
            out_grid = fn(grid)
            out_lines = from_grid(out_grid)
            if not counts_ok(out_lines):
                continue
            key = "\n".join(out_lines)
            if key in seen_maps:
                continue
            seen_maps.add(key)

            out_path = output_dir / f"{base}__{name}.txt"
            out_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
            generated += 1

    print(f"generated {generated} unique maps into {output_dir}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Augment KOH ASCII maps by symmetry transforms")
    parser.add_argument("--input-dir", default="map", help="directory containing source *.txt maps")
    parser.add_argument("--output-dir", default="map_aug", help="directory to write augmented maps")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    write_augmented(Path(args.input_dir), Path(args.output_dir))
