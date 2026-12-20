"""Infer the moves between two readings by searching with the simulator.

Given a known cube state and a later, possibly partial, observation of
some facelets, find the shortest move sequences that explain it. Readings
from video are partial (one or two faces, some cells hidden), so the search
returns every sequence up to max_depth that agrees with all observed cells,
shortest first. The caller combines this with timing and motion cues to
pick one.

An observation maps facelet index (0..53, URFDLB layout) to color letter.
Rotations (x, y, z) are part of the move set so that a regrip between
readings is explained instead of being mistaken for turns.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from .cube import FACES, Cube, move_permutation, parse_move

FACE_TURNS = [b + s for b in "UDLRFB" for s in ("", "'", "2")]
SLICE_TURNS = [b + s for b in "MES" for s in ("", "'", "2")]
ROTATION_MOVES = [b + s for b in "xyz" for s in ("", "'", "2")]
DEFAULT_MOVES = FACE_TURNS + ROTATION_MOVES


def face_observation(face: str, colors: str, mask: Iterable[bool] | None = None) -> dict[int, str]:
    """Build an observation from a 9-letter reading of one cube face."""
    base = FACES.index(face) * 9
    mask = list(mask) if mask is not None else [True] * 9
    return {base + i: c for i, (c, m) in enumerate(zip(colors, mask)) if m and c != "?"}


def _redundant(prev: str | None, nxt: str) -> bool:
    """Skip sequences like R R' or R L R (same axis, canonical order)."""
    if prev is None:
        return False
    p, n = parse_move(prev)[0], parse_move(nxt)[0]
    if p == n:
        return True
    axis = {"U": 0, "D": 0, "E": 0, "y": 0, "R": 1, "L": 1, "M": 1, "x": 1,
            "F": 2, "B": 2, "S": 2, "z": 2}
    if axis.get(p) == axis.get(n):
        order = "UDERLMxFBSyz"
        return order.index(p) > order.index(n)
    return False


def search(
    start: Cube | str,
    observation: Mapping[int, str],
    max_depth: int = 3,
    moves: list[str] | None = None,
    max_results: int = 20,
) -> list[list[str]]:
    """Return move sequences (shortest first) that turn start into a state
    matching every observed facelet."""
    moves = moves or DEFAULT_MOVES
    s0 = np.array(list(start.state if isinstance(start, Cube) else start))
    idx = np.array(list(observation.keys()), dtype=int)
    want = np.array([observation[i] for i in idx])
    perms = {m: move_permutation(m) for m in moves}

    results: list[list[str]] = []
    frontier: list[tuple[np.ndarray, list[str]]] = [(s0, [])]
    for depth in range(max_depth + 1):
        for state, seq in frontier:
            if np.array_equal(state[idx], want):
                results.append(seq)
                if len(results) >= max_results:
                    return results
        if results or depth == max_depth:
            break
        frontier = [
            (state[perms[m]], seq + [m])
            for state, seq in frontier
            for m in moves
            if not _redundant(seq[-1] if seq else None, m)
        ]
    return results
