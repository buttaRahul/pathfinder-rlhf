"""Matplotlib rendering of maps and paths (PNG + animated GIF)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from env.grid import GridMap, moves_to_path  # noqa: E402
from env.reward import simulate  # noqa: E402


def _valid_prefix(m: GridMap, moves: list[str]):
    valid, reached, fail, steps = simulate(m, moves)
    path = moves_to_path(m.start, moves)
    n = steps if not valid else len(moves)
    return path[: n + 1], (path[n + 1] if not valid else None), fail


def draw(m: GridMap, moves: list[str] | None = None, ax=None, title: str | None = None, upto: int | None = None):
    if ax is None:
        _, ax = plt.subplots(figsize=(4, 4))
    h, w = m.grid.shape
    ax.imshow(m.grid, cmap="Greys", vmin=0, vmax=1.3, origin="upper")
    ax.set_xticks([x - 0.5 for x in range(w + 1)], minor=True)
    ax.set_yticks([y - 0.5 for y in range(h + 1)], minor=True)
    ax.grid(which="minor", color="#cccccc", linewidth=0.5)
    ax.tick_params(which="both", length=0, labelbottom=False, labelleft=False)
    if moves:
        ok, bad, fail = _valid_prefix(m, moves)
        if upto is not None:
            ok = ok[: upto + 1]
            bad = bad if upto >= len(ok) else None
        ys, xs = zip(*ok)
        ax.plot(xs, ys, "-", color="#1f77b4", linewidth=2.5, alpha=0.85)
        if bad is not None:
            ax.plot([ok[-1][1], bad[1]], [ok[-1][0], bad[0]], "--", color="#d62728", linewidth=2)
            ax.plot(bad[1], bad[0], "x", color="#d62728", markersize=14, mew=3)
    ax.plot(m.start[1], m.start[0], "o", color="#2ca02c", markersize=12)
    ax.plot(m.goal[1], m.goal[0], "*", color="#ff7f0e", markersize=18)
    if title:
        ax.set_title(title, fontsize=9)
    return ax


def save_png(m: GridMap, moves: list[str] | None, path: str, title: str | None = None) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    draw(m, moves, ax, title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_gif(m: GridMap, moves: list[str], path: str, title: str | None = None, fps: int = 6) -> None:
    fig, ax = plt.subplots(figsize=(4, 4))
    n = len(moves)

    def frame(i):
        ax.clear()
        draw(m, moves, ax, title, upto=i)

    anim = FuncAnimation(fig, frame, frames=list(range(n + 1)) + [n] * fps, interval=1000 // fps)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
