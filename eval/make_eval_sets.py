"""Build the four frozen evaluation sets (run once; outputs are committed).

  in_dist        random + maze, 5x5..10x10        (same distribution as training)
  unseen_layout  rooms, 7x7..10x10                (layout family never seen in training)
  larger         random + maze, 12x12 and 14x14   (size generalization)
  trap           U-cup traps, 8x8..10x10          (greedy fails on every map by construction)

    python -m eval.make_eval_sets
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from env.maps import sample_map

EVAL_DIR = Path(__file__).parent / "eval_sets"
SPECS = {
    "in_dist": (10_001, ["random", "maze"], list(range(5, 11))),
    "unseen_layout": (10_002, ["rooms"], list(range(7, 11))),
    "larger": (10_003, ["random", "maze"], [12, 14]),
    "trap": (10_004, ["trap"], [8, 9, 10]),
}


def build(name: str, n: int):
    seed, kinds, sizes = SPECS[name]
    rng = np.random.default_rng(seed)
    seen, out = set(), []
    while len(out) < n:
        m = sample_map(rng, kinds[int(rng.integers(len(kinds)))], int(rng.choice(sizes)))
        if m.key() in seen:
            continue
        seen.add(m.key())
        out.append(m)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    for name in SPECS:
        maps = build(name, args.n)
        with open(EVAL_DIR / f"{name}.jsonl", "w") as f:
            for i, m in enumerate(maps):
                f.write(json.dumps({"id": f"{name}-{i:04d}", **m.to_dict()}) + "\n")
        print(f"{name:14s} {len(maps)} maps, mean opt_len {np.mean([m.opt_len for m in maps]):.1f}")


if __name__ == "__main__":
    main()
