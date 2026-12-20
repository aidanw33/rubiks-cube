"""Connect two cube states with a short move sequence (two-phase solver).

Used only where tracking failed: the moves are a computed shortest path, not
what the solver turned, and the solve file marks them with confidence 0.
The solver (pip package RubikTwoPhase) builds about 70 MB of tables the first
time, which takes a while; they are kept in the cache folder.
"""

from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path

import numpy as np

from .cube import CORNERS, EDGES, Cube

SOLVED = Cube().state
_COLOR_FACE = {SOLVED[9 * i + 4]: f for i, f in enumerate("URFDLB")}


def cache_dir() -> Path:
    d = Path(os.environ.get("RUBIKS_CACHE", Path.home() / ".cache" / "rubiks"))
    d.mkdir(parents=True, exist_ok=True)
    return d


def _origins(state: str) -> np.ndarray:
    """For each slot, the solved-cube slot its sticker came from."""
    o = np.arange(54)
    for pieces in (CORNERS, EDGES):
        lookup = {frozenset(SOLVED[q] for q in qs): qs for qs in pieces}
        for ps in pieces:
            cols = [state[p] for p in ps]
            qs = lookup[frozenset(cols)]
            for j, p in enumerate(ps):
                o[p] = next(q for q in qs if SOLVED[q] == cols[j])
    return o


_solver = None


def _load_solver():
    global _solver
    if _solver is None:
        cwd = os.getcwd()
        os.chdir(cache_dir())  # the package keeps its tables in ./twophase
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                import twophase.solver as sv
        finally:
            os.chdir(cwd)
        _solver = sv
    return _solver


def bridge(a: str, b: str, max_len: int = 22, timeout: float = 3.0) -> list[str]:
    """Face turns taking state a to state b (fixed frame, same centres)."""
    if a == b:
        return []
    sv = _load_solver()
    oa, ob = _origins(a), _origins(b)
    invb = np.argsort(ob)
    rel = "".join(SOLVED[invb[oa[j]]] for j in range(54))
    cwd = os.getcwd()
    os.chdir(cache_dir())
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            sol = sv.solve("".join(_COLOR_FACE[c] for c in rel), max_len, timeout)
    finally:
        os.chdir(cwd)
    moves = []
    for tok in sol.split("(")[0].split():
        moves.append(tok[0] + {1: "", 2: "2", 3: "'"}[int(tok[1])])
    if Cube(a).apply(" ".join(moves)).state != b:
        raise RuntimeError("bridge check failed")
    return moves
