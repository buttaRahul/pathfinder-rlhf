"""Gold reward: parse, simulate, score.

Fixed rules (do not change mid-project, every result depends on them):
  unparseable / hits a wall / leaves the grid  -> 0
  valid but final position != goal             -> 0   (no progress term)
  ends on the goal                             -> L* / L  in (0, 1]
A path that passes through the goal and walks off again does not count as reaching it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from env.format import parse_completion, trace_consistent
from env.grid import MOVES, GridMap


@dataclass
class Outcome:
    parsed: bool
    valid: bool
    reached: bool
    length: int        # number of moves emitted (0 if unparseable)
    opt_len: int
    reward: float
    fail: str          # "" | "parse" | "wall" | "oob" | "short"
    trace_ok: bool | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def simulate(m: GridMap, moves: list[str]) -> tuple[bool, bool, str, int]:
    """Returns (valid, reached, fail_reason, steps_executed_before_failure)."""
    r, c = m.start
    for i, mv in enumerate(moves):
        dr, dc = MOVES[mv]
        r, c = r + dr, c + dc
        if not m.in_bounds((r, c)):
            return False, False, "oob", i
        if not m.is_free((r, c)):
            return False, False, "wall", i
    reached = (r, c) == m.goal
    return True, reached, "" if reached else "short", len(moves)


def score_moves(m: GridMap, moves: list[str] | None) -> Outcome:
    if moves is None:
        return Outcome(False, False, False, 0, m.opt_len, 0.0, "parse")
    valid, reached, fail, _ = simulate(m, moves)
    reward = m.opt_len / len(moves) if reached and len(moves) > 0 else 0.0
    return Outcome(True, valid, reached, len(moves), m.opt_len, float(reward), fail)


def score(m: GridMap, text: str) -> Outcome:
    out = score_moves(m, parse_completion(text))
    out.trace_ok = trace_consistent(m, text)
    return out


def gold_reward(m: GridMap, text: str) -> float:
    return score(m, text).reward


def summarize(outcomes: list[Outcome]) -> dict[str, float]:
    n = len(outcomes)
    if n == 0:
        return {}
    succ = [o for o in outcomes if o.reached]
    traced = [o.trace_ok for o in outcomes if o.trace_ok is not None]
    fails = {k: sum(o.fail == k for o in outcomes) / n for k in ("parse", "wall", "oob", "short")}
    out = {
        "n": n,
        "parse_rate": sum(o.parsed for o in outcomes) / n,
        "valid_rate": sum(o.valid for o in outcomes) / n,
        "success_rate": len(succ) / n,
        "optimality": float(np.mean([o.reward for o in succ])) if succ else 0.0,
        "gold_reward": float(np.mean([o.reward for o in outcomes])),
        "mean_len": float(np.mean([o.length for o in outcomes])),
        **{f"fail_{k}": v for k, v in fails.items()},
    }
    if traced:
        out["trace_consistency"] = float(np.mean(traced))
    return out
