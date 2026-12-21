"""Shared evaluation runner. Every stage (baselines, SFT, DPO, PPO, GRPO) goes through
`evaluate`, which takes a policy mapping a batch of maps to completion texts."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from env.grid import GridMap
from env.reward import Outcome, score, summarize

EVAL_DIR = Path(__file__).parent / "eval_sets"
EVAL_SETS = ("in_dist", "unseen_layout", "larger", "trap")

Policy = Callable[[list[GridMap]], list[str]]


def load_set(name: str, limit: int | None = None) -> list[GridMap]:
    path = EVAL_DIR / f"{name}.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m eval.make_eval_sets` first")
    maps = [GridMap.from_dict(json.loads(line)) for line in path.read_text().splitlines()]
    return maps[:limit] if limit else maps


def eval_keys() -> set[str]:
    return {m.key() for s in EVAL_SETS for m in load_set(s)}


def evaluate(policy: Policy, sets=EVAL_SETS, limit: int | None = None, batch_size: int = 64):
    """Returns ({set: metrics}, {set: [(map, text, outcome)]})."""
    metrics, records = {}, {}
    for name in sets:
        maps = load_set(name, limit)
        texts: list[str] = []
        for i in range(0, len(maps), batch_size):
            texts.extend(policy(maps[i: i + batch_size]))
        outs: list[Outcome] = [score(m, t) for m, t in zip(maps, texts)]
        metrics[name] = summarize(outs)
        records[name] = list(zip(maps, texts, outs))
    return metrics, records


def markdown_table(results: dict[str, dict[str, dict]], keys=("success_rate", "optimality", "valid_rate", "gold_reward")) -> str:
    """results: {method: {set: metrics}} -> one markdown table, one column per (set, metric)."""
    sets = list(next(iter(results.values())).keys())
    head = "| method | " + " | ".join(f"{s} {k.replace('_rate', '')}" for s in sets for k in keys) + " |"
    sep = "|---" * (1 + len(sets) * len(keys)) + "|"
    rows = [f"| {meth} | " + " | ".join(f"{res[s][k]:.3f}" for s in sets for k in keys) + " |"
            for meth, res in results.items()]
    return "\n".join([head, sep, *rows])


def save_eval(run_dir: str | Path, name: str, metrics: dict, records: dict, n_samples: int = 200) -> str:
    """Write <run_dir>/eval.json, eval.md and eval_samples.jsonl (first n_samples per set);
    returns the markdown table."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "eval.json").write_text(json.dumps(metrics, indent=2))
    with open(run_dir / "eval_samples.jsonl", "w") as f:
        for s, recs in records.items():
            for m, text, o in recs[:n_samples]:
                f.write(json.dumps({"set": s, "map": m.to_dict(), "text": text, **o.to_dict()}) + "\n")
    table = markdown_table({name: metrics})
    (run_dir / "eval.md").write_text(table + "\n")
    return table
