"""Path solvers: A* (optimal), detour (valid but suboptimal teacher), greedy and random-walk baselines."""
from __future__ import annotations

import heapq

import numpy as np

from env.grid import MOVES, GridMap, Pos, moves_to_path, path_to_moves


def _manhattan(a: Pos, b: Pos) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar_path(m: GridMap, src: Pos, dst: Pos, rng: np.random.Generator | None = None) -> list[Pos] | None:
    """Shortest path src -> dst as a list of positions. rng randomizes tie-breaks so
    different optimal paths get sampled (gives the SFT data some diversity)."""
    if not (m.is_free(src) and m.is_free(dst)):
        return None
    counter = 0
    open_heap: list = [(_manhattan(src, dst), 0, 0.0, counter, src)]  # (f, -g, tie, n, pos)
    g = {src: 0}
    parent: dict[Pos, Pos] = {}
    closed: set[Pos] = set()
    while open_heap:
        _, neg_g, _, _, cur = heapq.heappop(open_heap)
        gc = -neg_g
        if cur in closed:
            continue
        if cur == dst:
            path = [cur]
            while cur in parent:
                cur = parent[cur]
                path.append(cur)
            return path[::-1]
        closed.add(cur)
        for _, nxt in m.free_neighbors(cur):
            ng = gc + 1
            if ng < g.get(nxt, 1 << 30):
                g[nxt] = ng
                parent[nxt] = cur
                counter += 1
                tie = float(rng.random()) if rng is not None else 0.0
                # prefer larger g on equal f (deeper first), then random tie-break
                heapq.heappush(open_heap, (ng + _manhattan(nxt, dst), -ng, tie, counter, nxt))
    return None


def astar(m: GridMap, rng: np.random.Generator | None = None) -> list[str] | None:
    path = astar_path(m, m.start, m.goal, rng)
    return None if path is None else path_to_moves(path)


def loop_erase(path: list[Pos]) -> list[Pos]:
    out: list[Pos] = []
    index: dict[Pos, int] = {}
    for p in path:
        if p in index:
            cut = index[p]
            for q in out[cut + 1:]:
                del index[q]
            out = out[: cut + 1]
        else:
            index[p] = len(out)
            out.append(p)
    return out


def detour(
    m: GridMap,
    rng: np.random.Generator,
    min_ratio: float = 0.4,
    max_tries: int = 30,
) -> list[str] | None:
    """Valid, loop-free, strictly suboptimal path via a random waypoint.

    Returns None if no detour with optimality ratio in [min_ratio, 1) was found
    (e.g. corridor maps where every simple path is optimal)."""
    free = np.argwhere(m.grid == 0)
    for _ in range(max_tries):
        wp = tuple(int(x) for x in free[rng.integers(len(free))])
        if wp in (m.start, m.goal):
            continue
        a = astar_path(m, m.start, wp, rng)
        b = astar_path(m, wp, m.goal, rng)
        if a is None or b is None:
            continue
        path = loop_erase(a + b[1:])
        L = len(path) - 1
        if L > m.opt_len and m.opt_len / L >= min_ratio:
            return path_to_moves(path)
    return None


def greedy(m: GridMap, max_steps: int | None = None) -> list[str]:
    """Greedy best-first without backtracking: step to the unvisited free neighbour
    closest (Manhattan) to the goal; stop when stuck. Fails on trap maps by design."""
    max_steps = max_steps or 4 * m.grid.size
    pos, visited, moves = m.start, {m.start}, []
    while pos != m.goal and len(moves) < max_steps:
        cands = [(_manhattan(q, m.goal), i, mv, q) for i, (mv, q) in enumerate(m.free_neighbors(pos)) if q not in visited]
        if not cands:
            break
        _, _, mv, pos = min(cands)
        visited.add(pos)
        moves.append(mv)
    return moves


def random_walk(m: GridMap, rng: np.random.Generator, budget_factor: float = 4.0) -> list[str]:
    """Random wall-avoiding walk; stops on reaching the goal or after budget_factor * opt_len steps."""
    budget = max(1, int(budget_factor * max(m.opt_len, 1)))
    pos, moves = m.start, []
    while pos != m.goal and len(moves) < budget:
        nb = m.free_neighbors(pos)
        if not nb:
            break
        mv, pos = nb[rng.integers(len(nb))]
        moves.append(mv)
    return moves


__all__ = ["astar", "astar_path", "detour", "greedy", "random_walk", "loop_erase", "moves_to_path", "MOVES"]
