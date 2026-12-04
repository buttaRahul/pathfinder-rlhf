"""Generate SFT data from a *noisy* teacher: frac_optimal A* paths, the rest valid
detours (optimality 0.4-1). The SFT model should come out mostly valid but suboptimal,
leaving the RL stages something to improve.

    python -m data.make_sft --out data/sft_moves.jsonl
    python -m data.make_sft --trace --out data/sft_trace.jsonl

Same seed => same maps and same paths for both variants (only the completion text differs).
Maps that appear in any eval set are skipped.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

from env.format import format_completion, format_prompt
from env.maps import TRAIN_KINDS, sample_map
from env.solvers import astar, detour
from eval.evaluate import eval_keys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--frac_optimal", type=float, default=0.5)
    ap.add_argument("--min_size", type=int, default=5)
    ap.add_argument("--max_size", type=int, default=10)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    banned = eval_keys()
    seen: set[str] = set()
    stats: Counter = Counter()
    rows = []
    while len(rows) < args.n:
        kind = TRAIN_KINDS[int(rng.integers(len(TRAIN_KINDS)))]
        m = sample_map(rng, kind, int(rng.integers(args.min_size, args.max_size + 1)))
        k = m.key()
        if k in banned or k in seen:
            stats["skipped_dup"] += 1
            continue
        seen.add(k)
        teacher = "astar"
        moves = None
        if rng.random() >= args.frac_optimal:
            moves = detour(m, rng)
            teacher = "detour" if moves is not None else "astar_fallback"
        if moves is None:
            moves = astar(m, rng)
        stats[teacher] += 1
        rows.append({
            "prompt": format_prompt(m),
            "completion": format_completion(m, moves, trace=args.trace),
            "teacher": teacher,
            "optimality": m.opt_len / len(moves),
            "map": m.to_dict(),
        })

    n_val = int(len(rows) * args.val_frac)
    for split, part in (("val", rows[:n_val]), ("train", rows[n_val:])):
        path = args.out.replace(".jsonl", f".{split}.jsonl")
        with open(path, "w") as f:
            for r in part:
                f.write(json.dumps(r) + "\n")
        print(f"wrote {len(part)} -> {path}")
    print(dict(stats), "mean teacher optimality:", round(float(np.mean([r["optimality"] for r in rows])), 3))


if __name__ == "__main__":
    main()
