"""Find when the first two layers are done, and the last-layer case then.

With white on top in the fixed frame, "F2L done" means the U face and the
top two rows of every side are solved, and only the D (last) layer varies:
62,208 states counting the D layer's turn. Scoring all of them against a few
seconds of readings pins down both the moment and the case, which gives a
known state in the middle of the solve to track from in both directions.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .cube import FACES, Cube, move_permutation
from .track import _face_slots, _mismatches, _obs_faces, _scheme_faces, _segment_obs, state_to_ints

_GENERATORS = ("D", "L D L' D L D2 L'", "F L D L' D' F'", "L D L' D' L' F L2 D' L' D' L D L' F'")


def _perm(alg: str) -> np.ndarray:
    p = np.arange(54)
    for t in alg.split():
        p = p[move_permutation(t)]
    return p


@lru_cache(maxsize=1)
def last_layer_states() -> np.ndarray:
    """All cubes (int colors) whose first two layers are solved, white up."""
    start = state_to_ints(Cube().state)
    perms = [_perm(g) for g in _GENERATORS]
    seen = {start.tobytes()}
    frontier = [start]
    while frontier:
        nxt = []
        for x in frontier:
            for p in perms:
                y = x[p]
                for _ in range(3):
                    k = y.tobytes()
                    if k not in seen:
                        seen.add(k)
                        nxt.append(y)
                    y = y[p]
        frontier = nxt
    return np.array([np.frombuffer(k, dtype=start.dtype) for k in seen])


@dataclass
class F2LDone:
    segment: int  # first segment of the window that fits
    t: float
    states: list[tuple[str, float]]  # candidate cubes then, with relative cost
    fit: float  # window cost as a fraction of calling every reading garbage


def segment_scores(segments, indices) -> dict[int, tuple[np.ndarray, float, int]]:
    """Per segment: (best cost of each last-layer state over the four D-layer
    turns, cost of calling the readings garbage, number of side faces read)."""
    A = last_layer_states()
    pD = move_permutation("D")
    variants = [A]
    for _ in range(3):
        variants.append(variants[-1][:, pD])
    face_of = _scheme_faces({f: Cube().state[FACES.index(f) * 9 + 4] for f in FACES})
    out = {}
    for si in indices:
        obs = _segment_obs(segments[si], face_of)
        if not obs:
            continue
        faces = _obs_faces(obs)
        best = None
        for B in variants:
            _, nats, _ = _mismatches({f: B[:, _face_slots(f).ravel()] for f in faces}, obs, 2)
            best = nats if best is None else np.minimum(best, nats)
        sides = sum(1 for c in segments[si].faces if c not in ("W", "Y"))
        out[si] = (best.astype(np.float32), sum(r.garbage for r in obs), sides)
    return out


def find_f2l_done(segments, lo: int, hi: int, keep: int = 8, progress=None) -> F2LDone | None:
    """Earliest window of read segments in lo..hi that one last-layer state
    explains well while all four side faces are seen (so every middle-layer
    edge is checked). Falls back to three sides and a tighter fit."""
    if progress:
        progress("looking for the moment the first two layers are done")
    scores = segment_scores(segments, range(lo, hi + 1))
    idx = sorted(scores)
    A = last_layer_states()
    letters = "WYGBRO"
    for need_sides, max_fit in ((4, 0.3), (3, 0.2)):
        found = None
        for window in (10, 15, 20):
            for w in range(0, len(idx) - window + 1):
                if found is not None and idx[w] >= found[0][0]:
                    break
                win = idx[w:w + window]
                sides = {c for i in win for c, fo in segments[i].faces.items()
                         if c not in "WY" and sum(fo.known) >= 6}
                if len(sides) < need_sides:
                    continue
                tot = sum(scores[i][0] for i in win)
                garbage = sum(scores[i][1] for i in win)
                if float(tot.min()) <= max_fit * garbage:
                    found = (win, tot, garbage)
                    break
        if found is not None:
            win, tot, garbage = found
            best = float(tot.min())
            order = np.argsort(tot)[:keep]
            states = [("".join(letters[c] for c in A[k]), float(tot[k] - best)) for k in order]
            return F2LDone(win[0], segments[win[0]].t0, states, best / garbage)
    return None
