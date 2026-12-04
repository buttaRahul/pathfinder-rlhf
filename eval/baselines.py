"""Reference baselines on the frozen eval sets: random walk, greedy, A* (upper bound).

    python -m eval.baselines            -> results/baselines.{md,json} + example renders
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from env.format import format_completion
from env.solvers import astar, greedy, random_walk
from eval.evaluate import evaluate, markdown_table

OUT = Path(__file__).parents[1] / "results"


def main():
    rng = np.random.default_rng(0)
    policies = {
        "random": lambda ms: [format_completion(m, random_walk(m, rng)) for m in ms],
        "greedy": lambda ms: [format_completion(m, greedy(m)) for m in ms],
        "astar": lambda ms: [format_completion(m, astar(m)) for m in ms],
    }
    results, records = {}, {}
    for name, pol in policies.items():
        results[name], records[name] = evaluate(pol)
    OUT.mkdir(exist_ok=True)
    (OUT / "baselines.json").write_text(json.dumps(results, indent=2))
    table = markdown_table(results)
    (OUT / "baselines.md").write_text(table + "\n")
    print(table)

    # a few renders for the README: greedy failing on trap maps vs A*
    from env.grid import GridMap  # noqa: F401
    from env.format import parse_completion
    from env.render import save_gif, save_png
    fig_dir = OUT / "figures"
    fig_dir.mkdir(exist_ok=True)
    for i, (m, text, o) in enumerate(records["greedy"]["trap"][:3]):
        save_png(m, parse_completion(text), str(fig_dir / f"trap{i}_greedy.png"), f"greedy: {o.fail or 'ok'}")
        save_png(m, astar(m), str(fig_dir / f"trap{i}_astar.png"), f"A*: {m.opt_len} moves")
    m = records["astar"]["in_dist"][0][0]
    save_gif(m, astar(m), str(fig_dir / "astar_example.gif"), "A*")


if __name__ == "__main__":
    main()
