"""Preference pairs from scored rollouts (data/sample_rollouts.py), for the reward model and DPO.

    python -m data.make_prefs --rollouts data/rollouts*.jsonl --out data/prefs.jsonl \\
        [--pairs_per_map 2 --label bt --bt_temperature 0.1]

Per map: drop samples that never emitted EOS (training appends EOS to every completion, so a
truncated sample cannot be represented faithfully), deduplicate identical texts, and draw up to
`pairs_per_map` pairs whose gold rewards differ by more than `min_margin`. Equal-reward pairs
(both failing, or both equally long successes) carry no preference and are skipped.

Labels (the "annotator"):
  gold  chosen = higher gold reward (noise-free)
  bt    Bradley-Terry annotator: P(a preferred over b) = sigmoid((r_a - r_b) / bt_temperature), so close pairs
        (e.g. two successes of slightly different length) are sometimes labelled the wrong way
`label_correct` records whether the chosen side really has the higher gold reward.

Splits are by map, so no map's pairs are in both train and val. Output: <out>.train.jsonl,
<out>.val.jsonl and <out>.stats.json. Rows: {"map_id", "map", "prompt", "chosen", "rejected",
"reward_chosen", "reward_rejected", "fail_chosen", "fail_rejected", "label_correct"}.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


def pair_kind(r_hi: float, r_lo: float) -> str:
    return "success_vs_fail" if r_lo == 0.0 else "success_vs_success"


def build_pairs(rows: list[dict], rng: np.random.Generator, pairs_per_map: int = 2, min_margin: float = 0.0,
                label: str = "gold", bt_temperature: float = 0.1) -> tuple[list[dict], Counter]:
    pairs, stats = [], Counter()
    for row in rows:
        stats["maps"] += 1
        uniq = {}
        for s in row["samples"]:
            if not s["ended"]:
                stats["samples_truncated"] += 1
                continue
            uniq.setdefault(s["text"], s)
        cands = list(uniq.values())
        stats["samples_unique"] += len(cands)
        options = [(a, b) for i, a in enumerate(cands) for b in cands[i + 1:]
                   if abs(a["reward"] - b["reward"]) > min_margin]
        if not options:
            stats["maps_without_pairs"] += 1
            continue
        for j in rng.permutation(len(options))[:pairs_per_map]:
            a, b = options[j]
            hi, lo = (a, b) if a["reward"] > b["reward"] else (b, a)
            if label == "gold":
                chosen, rejected = hi, lo
            elif label == "bt":
                p_hi = 1.0 / (1.0 + math.exp(-(hi["reward"] - lo["reward"]) / bt_temperature))
                chosen, rejected = (hi, lo) if rng.random() < p_hi else (lo, hi)
            else:
                raise ValueError(f"label must be gold or bt, got {label!r}")
            stats[pair_kind(hi["reward"], lo["reward"])] += 1
            stats["label_correct"] += chosen is hi
            pairs.append({
                "map_id": row["id"], "map": row["map"], "prompt": row["prompt"],
                "chosen": chosen["text"], "rejected": rejected["text"],
                "reward_chosen": chosen["reward"], "reward_rejected": rejected["reward"],
                "fail_chosen": chosen["fail"], "fail_rejected": rejected["fail"],
                "label_correct": chosen is hi,
            })
    stats["pairs"] = len(pairs)
    return pairs, stats


def split_by_map(pairs: list[dict], val_frac: float, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    ids = sorted({p["map_id"] for p in pairs})
    val_ids = set(rng.permutation(ids)[: int(round(len(ids) * val_frac))].tolist())
    return [p for p in pairs if p["map_id"] not in val_ids], [p for p in pairs if p["map_id"] in val_ids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", nargs="+", required=True, help="rollout jsonl files (globs ok)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pairs_per_map", type=int, default=2)
    ap.add_argument("--min_margin", type=float, default=0.0)
    ap.add_argument("--label", default="gold", choices=["gold", "bt"])
    ap.add_argument("--bt_temperature", type=float, default=0.1)
    ap.add_argument("--val_frac", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from data.sample_rollouts import rollout_stats

    files = sorted({f for pat in args.rollouts for f in glob.glob(pat)})
    if not files:
        raise FileNotFoundError(f"no rollout files match {args.rollouts}")
    rows = [json.loads(line) for f in files for line in open(f)]
    rows.sort(key=lambda r: r["id"])  # shard order must not change the pairs
    rng = np.random.default_rng(args.seed)
    pairs, stats = build_pairs(rows, rng, args.pairs_per_map, args.min_margin, args.label, args.bt_temperature)
    train, val = split_by_map(pairs, args.val_frac, rng)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for split, part in (("train", train), ("val", val)):
        with open(out.with_name(out.name.replace(".jsonl", f".{split}.jsonl")), "w") as f:
            for p in part:
                f.write(json.dumps(p) + "\n")
    summary = {
        "args": vars(args), "files": files,
        "rollouts": rollout_stats(files),
        "pairs": dict(stats), "train_pairs": len(train), "val_pairs": len(val),
        "label_accuracy": stats["label_correct"] / max(stats["pairs"], 1),
    }
    out.with_name(out.name.replace(".jsonl", ".stats.json")).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
