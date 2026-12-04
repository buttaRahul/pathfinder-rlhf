"""Core grid-map type and BFS utilities.

Coordinates are (row, col), 0-indexed, row 0 at the top. U decreases row, R increases col.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

FREE, WALL = 0, 1
MOVES: dict[str, tuple[int, int]] = {"U": (-1, 0), "D": (1, 0), "L": (0, -1), "R": (0, 1)}
Pos = tuple[int, int]


def bfs_dist(grid: np.ndarray, src: Pos) -> np.ndarray:
    """Shortest-path distance from src to every cell (-1 = unreachable or wall)."""
    h, w = grid.shape
    dist = np.full((h, w), -1, dtype=np.int32)
    if grid[src] == WALL:
        return dist
    dist[src] = 0
    q = deque([src])
    while q:
        r, c = q.popleft()
        for dr, dc in MOVES.values():
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and grid[nr, nc] == FREE and dist[nr, nc] < 0:
                dist[nr, nc] = dist[r, c] + 1
                q.append((nr, nc))
    return dist


@dataclass(eq=False)
class GridMap:
    grid: np.ndarray  # (H, W) uint8, FREE / WALL
    start: Pos
    goal: Pos
    kind: str = "random"
    opt_len: int = -1  # A*/BFS shortest path length; filled in automatically

    def __post_init__(self) -> None:
        self.grid = np.asarray(self.grid, dtype=np.uint8)
        self.start = (int(self.start[0]), int(self.start[1]))
        self.goal = (int(self.goal[0]), int(self.goal[1]))
        if self.opt_len < 0:
            self.opt_len = int(bfs_dist(self.grid, self.start)[self.goal])

    @property
    def shape(self) -> tuple[int, int]:
        return self.grid.shape  # type: ignore[return-value]

    @property
    def solvable(self) -> bool:
        return self.opt_len >= 0

    def in_bounds(self, p: Pos) -> bool:
        return 0 <= p[0] < self.grid.shape[0] and 0 <= p[1] < self.grid.shape[1]

    def is_free(self, p: Pos) -> bool:
        return self.in_bounds(p) and self.grid[p] == FREE

    def free_neighbors(self, p: Pos) -> list[tuple[str, Pos]]:
        out = []
        for m, (dr, dc) in MOVES.items():
            q = (p[0] + dr, p[1] + dc)
            if self.is_free(q):
                out.append((m, q))
        return out

    # ---- serialization -------------------------------------------------
    def rows(self) -> list[str]:
        return ["".join("#" if v == WALL else "." for v in row) for row in self.grid]

    def key(self) -> str:
        """Identity used for de-duplicating train data against eval sets."""
        return "|".join(self.rows()) + f"|{self.start}|{self.goal}"

    def to_dict(self) -> dict:
        return {
            "rows": self.rows(),
            "start": list(self.start),
            "goal": list(self.goal),
            "kind": self.kind,
            "opt_len": self.opt_len,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "GridMap":
        grid = np.array([[WALL if ch == "#" else FREE for ch in row] for row in d["rows"]], dtype=np.uint8)
        return cls(grid, tuple(d["start"]), tuple(d["goal"]), d.get("kind", "random"), d.get("opt_len", -1))

    @classmethod
    def from_ascii(cls, text: str, kind: str = "handmade") -> "GridMap":
        """Build from rows like '#.S..' (spaces ignored). Handy for tests."""
        rows = [r.replace(" ", "") for r in text.strip().splitlines()]
        start = goal = None
        grid = np.zeros((len(rows), len(rows[0])), dtype=np.uint8)
        for r, row in enumerate(rows):
            for c, ch in enumerate(row):
                if ch == "#":
                    grid[r, c] = WALL
                elif ch == "S":
                    start = (r, c)
                elif ch == "G":
                    goal = (r, c)
        assert start is not None and goal is not None, "map needs S and G"
        return cls(grid, start, goal, kind)


def moves_to_path(start: Pos, moves: list[str]) -> list[Pos]:
    path = [start]
    r, c = start
    for m in moves:
        dr, dc = MOVES[m]
        r, c = r + dr, c + dc
        path.append((r, c))
    return path


def path_to_moves(path: list[Pos]) -> list[str]:
    inv = {v: k for k, v in MOVES.items()}
    return [inv[(b[0] - a[0], b[1] - a[1])] for a, b in zip(path, path[1:])]
