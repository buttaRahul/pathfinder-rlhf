"""Map generators.

Layout families:
  random : i.i.d. obstacles, density 15-35%            (train)
  maze   : braided recursive-backtracker corridors       (train)
  rooms  : rooms separated by walls with doors           (held out: "unseen layout" eval set)
  trap   : U-shaped cup around the start, opening facing away
           from the goal; kept only if the greedy baseline fails  (trap eval set)
"""
from __future__ import annotations

import numpy as np

from env.grid import FREE, WALL, GridMap, bfs_dist

TRAIN_KINDS = ("random", "maze")
ALL_KINDS = ("random", "maze", "rooms", "trap")


def _min_dist(h: int, w: int) -> int:
    return max(2, (h + w) // 3)


def place_start_goal(rng: np.random.Generator, grid: np.ndarray, min_dist: int, tries: int = 20):
    free = np.argwhere(grid == FREE)
    if len(free) < 2:
        return None
    for _ in range(tries):
        s = tuple(int(x) for x in free[rng.integers(len(free))])
        d = bfs_dist(grid, s)
        cand = np.argwhere(d >= min_dist)
        if len(cand):
            g = tuple(int(x) for x in cand[rng.integers(len(cand))])
            return s, g
    return None


def gen_random(rng: np.random.Generator, h: int, w: int, density: float | None = None) -> np.ndarray:
    density = rng.uniform(0.15, 0.35) if density is None else density
    return (rng.random((h, w)) < density).astype(np.uint8)


def gen_maze(rng: np.random.Generator, h: int, w: int, braid: float = 0.15) -> np.ndarray:
    """Cells live at even coordinates; carve with DFS, then knock out a fraction of
    the remaining internal walls so mazes have loops (otherwise no detours exist)."""
    grid = np.full((h, w), WALL, dtype=np.uint8)
    ch, cw = (h + 1) // 2, (w + 1) // 2
    seen = np.zeros((ch, cw), dtype=bool)
    stack = [(int(rng.integers(ch)), int(rng.integers(cw)))]
    seen[stack[0]] = True
    grid[2 * stack[0][0], 2 * stack[0][1]] = FREE
    while stack:
        r, c = stack[-1]
        nbrs = [(r + dr, c + dc) for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
                if 0 <= r + dr < ch and 0 <= c + dc < cw and not seen[r + dr, c + dc]]
        if not nbrs:
            stack.pop()
            continue
        nr, nc = nbrs[rng.integers(len(nbrs))]
        seen[nr, nc] = True
        grid[2 * nr, 2 * nc] = FREE
        grid[r + nr, c + nc] = FREE  # wall between (2r,2c) and (2nr,2nc)
        stack.append((nr, nc))
    # braid: remove walls that separate two free cells in a straight line
    for r in range(h):
        for c in range(w):
            if grid[r, c] != WALL or rng.random() >= braid:
                continue
            horiz = 0 < c < w - 1 and grid[r, c - 1] == FREE and grid[r, c + 1] == FREE
            vert = 0 < r < h - 1 and grid[r - 1, c] == FREE and grid[r + 1, c] == FREE
            if horiz or vert:
                grid[r, c] = FREE
    return grid


def gen_rooms(rng: np.random.Generator, h: int, w: int, clutter: float = 0.05) -> np.ndarray:
    grid = (rng.random((h, w)) < clutter).astype(np.uint8)
    vc = int(rng.integers(2, w - 2)) if w >= 6 else None
    hr = int(rng.integers(2, h - 2)) if h >= 6 else None
    if vc is not None:
        grid[:, vc] = WALL
    if hr is not None:
        grid[hr, :] = WALL
    # one door per wall segment
    if vc is not None:
        segs = [(0, hr), (hr + 1, h)] if hr is not None else [(0, h)]
        for a, b in segs:
            if b > a:
                grid[int(rng.integers(a, b)), vc] = FREE
    if hr is not None:
        segs = [(0, vc), (vc + 1, w)] if vc is not None else [(0, w)]
        for a, b in segs:
            if b > a:
                grid[hr, int(rng.integers(a, b))] = FREE
    return grid


def gen_trap(rng: np.random.Generator, h: int, w: int):
    """Returns (grid, start, goal) before random rotation/flip. Needs h >= 7, w >= 8."""
    grid = gen_random(rng, h, w, density=0.05)
    k = int(rng.integers(1, 3))  # arm offset from the start row
    sr = int(rng.integers(k, h - k))
    sc = int(rng.integers(2, max(3, w // 2 - 1)))
    grid[sr - k: sr + k + 1, sc - 1: sc + 1] = FREE  # cup interior
    grid[sr - k: sr + k + 1, sc + 1] = WALL           # closed side, facing the goal
    grid[sr - k, sc - 1: sc + 2] = WALL               # arms
    grid[sr + k, sc - 1: sc + 2] = WALL
    grid[sr - k + 1: sr + k, sc - 2] = FREE           # keep the mouth open
    goal_cols = np.arange(sc + 3, w)
    if len(goal_cols) == 0:
        return None
    gr, gc = int(rng.integers(h)), int(goal_cols[rng.integers(len(goal_cols))])
    grid[gr, gc] = FREE
    return grid, (sr, sc), (gr, gc)


def _rotate_flip(rng: np.random.Generator, grid: np.ndarray, s, g):
    marked = grid.astype(np.int8).copy()
    marked[s] = 2
    marked[g] = 3
    marked = np.rot90(marked, int(rng.integers(4)))
    if rng.random() < 0.5:
        marked = np.fliplr(marked)
    s2 = tuple(int(x) for x in np.argwhere(marked == 2)[0])
    g2 = tuple(int(x) for x in np.argwhere(marked == 3)[0])
    out = (marked == 1).astype(np.uint8)
    return out, s2, g2


def sample_map(rng: np.random.Generator, kind: str, h: int, w: int | None = None, max_tries: int = 200) -> GridMap:
    """Sample a solvable map of the given kind (rejection sampling)."""
    from env.solvers import greedy  # local import: solvers depends on grid only

    w = h if w is None else w
    for _ in range(max_tries):
        if kind == "trap":
            out = gen_trap(rng, h, w)
            if out is None:
                continue
            grid, s, g = _rotate_flip(rng, *out)
            m = GridMap(grid, s, g, kind)
            if not m.solvable or m.opt_len < _min_dist(h, w):
                continue
            moves = greedy(m)
            from env.grid import moves_to_path
            if moves_to_path(m.start, moves)[-1] == m.goal:
                continue  # greedy solves it -> not a trap
            return m
        gen = {"random": gen_random, "maze": gen_maze, "rooms": gen_rooms}[kind]
        grid = gen(rng, h, w)
        sg = place_start_goal(rng, grid, _min_dist(h, w))
        if sg is None:
            continue
        m = GridMap(grid, sg[0], sg[1], kind)
        if m.solvable:
            return m
    raise RuntimeError(f"could not sample a {kind} map of size {h}x{w}")
