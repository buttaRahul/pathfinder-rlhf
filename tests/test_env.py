import numpy as np
import pytest

from env import (GridMap, astar, detour, format_completion, format_prompt, gold_reward, greedy,
                 parse_completion, random_walk, sample_map, score, summarize)
from env.format import parse_trace, trace_consistent
from env.grid import bfs_dist, moves_to_path
from env.maps import ALL_KINDS
from env.solvers import loop_erase

M = GridMap.from_ascii("""
S . . #
# # . #
. . . .
G # . .
""")


# ---------------- hand-built gold reward cases ----------------
@pytest.mark.parametrize("text,reward,fail", [
    ("moves: R R D D L L D", 1.0, ""),            # optimal, 7 moves
    ("moves: R R D D L D", 0.0, "wall"),            # (2,1) -> D into the wall at (3,1)
    ("moves: R R D D R D L U L L D", 7 / 11, ""),  # valid 11-move detour
    ("moves: R R D D L L", 0.0, "short"),         # valid, stops one step short
    ("moves: D", 0.0, "wall"),
    ("moves: U", 0.0, "oob"),
    ("moves: L", 0.0, "oob"),
    ("moves:", 0.0, "short"),
    ("R R D D L L D", 0.0, "parse"),              # missing prefix
    ("moves: R R X", 0.0, "parse"),
    ("moves: RR D", 0.0, "parse"),
    ("moves: R R D D L L D extra", 0.0, "parse"),
])
def test_gold_reward_handmade(text, reward, fail):
    o = score(M, text)
    assert o.reward == pytest.approx(reward)
    assert o.fail == fail


def test_suboptimal_ratio():
    # 7 optimal; this path is 9: detour through (2,3) then back
    text = "moves: R R D D R L L L D"
    o = score(M, text)
    assert o.reached and o.length == 9
    assert o.reward == pytest.approx(7 / 9)


def test_pass_through_goal_does_not_count():
    assert gold_reward(M, "moves: R R D D L L D U") == 0.0


def test_trailing_whitespace_ok():
    assert gold_reward(M, "moves: R R D D L L D\n") == 1.0


# ---------------- format / parse ----------------
def test_prompt_format_spaced():
    p = format_prompt(M)
    assert "S . . #\n# # . #\n. . . .\nG # . ." in p


def test_trace_roundtrip():
    moves = astar(M)
    t = format_completion(M, moves, trace=True)
    assert parse_completion(t) == moves
    assert parse_trace(t) == moves_to_path(M.start, moves)
    assert trace_consistent(M, t) is True
    bad = t.replace("(0,1)", "(1,1)")
    assert trace_consistent(M, bad) is False
    assert gold_reward(M, bad) == 1.0  # gold reward only looks at the moves


def test_serialization_roundtrip():
    rng = np.random.default_rng(0)
    for kind in ALL_KINDS:
        m = sample_map(rng, kind, 9)
        m2 = GridMap.from_dict(m.to_dict())
        assert m2.key() == m.key() and m2.opt_len == m.opt_len and m2.kind == kind


# ---------------- solvers ----------------
@pytest.mark.parametrize("kind", ALL_KINDS)
def test_astar_matches_bfs_and_detour_is_suboptimal(kind):
    rng = np.random.default_rng(1)
    for _ in range(100):
        m = sample_map(rng, kind, int(rng.integers(8, 11)))
        assert m.opt_len == bfs_dist(m.grid, m.start)[m.goal]
        for r in (None, rng):
            mv = astar(m, r)
            assert len(mv) == m.opt_len and gold_reward(m, format_completion(m, mv)) == 1.0
        d = detour(m, rng)
        if d is not None:
            o = score(m, format_completion(m, d))
            assert o.reached and 0.4 <= o.reward < 1.0
            path = moves_to_path(m.start, d)
            assert len(set(path)) == len(path), "detour must be loop-free"


def test_loop_erase():
    p = [(0, 0), (0, 1), (1, 1), (1, 0), (0, 0), (0, 1), (0, 2)]
    assert loop_erase(p) == [(0, 0), (0, 1), (0, 2)]


def test_greedy_fails_on_traps_and_random_walk_is_valid():
    rng = np.random.default_rng(2)
    for _ in range(50):
        m = sample_map(rng, "trap", 9)
        assert not score(m, format_completion(m, greedy(m))).reached
        o = score(m, format_completion(m, random_walk(m, rng)))
        assert o.valid


def test_generators_deterministic():
    a = [sample_map(np.random.default_rng(7), k, 9).key() for k in ALL_KINDS]
    b = [sample_map(np.random.default_rng(7), k, 9).key() for k in ALL_KINDS]
    assert a == b


def test_summarize():
    s = summarize([score(M, "moves: R R D D L L D"), score(M, "garbage"), score(M, "moves: R R D D R L L L D")])
    assert s["parse_rate"] == pytest.approx(2 / 3)
    assert s["success_rate"] == pytest.approx(2 / 3)
    assert s["optimality"] == pytest.approx((1 + 7 / 9) / 2)
    assert s["gold_reward"] == pytest.approx((1 + 7 / 9) / 3)


def test_render_smoke(tmp_path):
    from env.render import save_gif, save_png
    save_png(M, ["R", "R", "D", "D", "L", "L", "D"], str(tmp_path / "a.png"))
    save_png(M, ["D"], str(tmp_path / "b.png"))  # wall hit drawn
    save_gif(M, ["R", "R", "D"], str(tmp_path / "c.gif"))
    assert (tmp_path / "a.png").stat().st_size > 0 and (tmp_path / "c.gif").stat().st_size > 0
