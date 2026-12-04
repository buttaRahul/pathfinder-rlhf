"""Text format for prompts and completions, and the (strict) completion parser.

Prompt (cells space-separated so BPE never merges runs like '....'):

    Find a path from S to G. '#' is a wall, '.' is free. Moves: U D L R.
    # . . S
    . # . .
    G . . .

Completion, two variants:
    moves only : "moves: L D D L"
    with trace : "trace: (0,3) (0,2) (1,2) (2,2) (2,1) moves: L D D L"   (trace includes the start)
"""
from __future__ import annotations

import re

from env.grid import WALL, GridMap, Pos, moves_to_path

HEADER = "Find a path from S to G. '#' is a wall, '.' is free. Moves: U D L R."


def render_grid(m: GridMap) -> str:
    lines = []
    for r in range(m.grid.shape[0]):
        cells = []
        for c in range(m.grid.shape[1]):
            if (r, c) == m.start:
                cells.append("S")
            elif (r, c) == m.goal:
                cells.append("G")
            else:
                cells.append("#" if m.grid[r, c] == WALL else ".")
        lines.append(" ".join(cells))
    return "\n".join(lines)


def format_prompt(m: GridMap) -> str:
    return f"{HEADER}\n{render_grid(m)}\n"


def format_completion(m: GridMap, moves: list[str], trace: bool = False) -> str:
    body = "moves:" + "".join(f" {mv}" for mv in moves)
    if not trace:
        return body
    path = moves_to_path(m.start, moves)
    return "trace: " + " ".join(f"({r},{c})" for r, c in path) + " " + body


_COMPLETION_RE = re.compile(r"^\s*(?:trace:((?:\s*\(\d+,\d+\))+)\s+)?moves:((?:[ \t]+[UDLR])*)\s*$")
_POS_RE = re.compile(r"\((\d+),(\d+)\)")


def parse_completion(text: str) -> list[str] | None:
    """Moves list, or None if the text is malformed in any way (strict on purpose:
    a lenient parser is something RL will learn to exploit)."""
    mt = _COMPLETION_RE.match(text)
    if mt is None:
        return None
    return mt.group(2).split()


def parse_trace(text: str) -> list[Pos] | None:
    mt = _COMPLETION_RE.match(text)
    if mt is None or mt.group(1) is None:
        return None
    return [(int(a), int(b)) for a, b in _POS_RE.findall(mt.group(1))]


def trace_consistent(m: GridMap, text: str) -> bool | None:
    """Does the written trace match the path the moves actually take? None if no trace."""
    tr, moves = parse_trace(text), parse_completion(text)
    if tr is None or moves is None:
        return None
    return tr == moves_to_path(m.start, moves)
