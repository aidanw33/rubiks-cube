"""Look back over a stretch and ask whether some other turns explain it better.

The tracker decides frame by frame which turns were made. A turn made out of
sight costs it more than the frames right after can earn back, so the cube
that is really there can be dropped long before the pictures speak for it. How
the cube is held, though, is mostly right even then. Given the poses, every
sticker of every frame has a known place in the picture, and what any cube
would score there is a sum of table entries. That makes it cheap to try
thousands of cubes, with a turn put in anywhere, over many frames at once.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from .cube import _BASE, _NORMAL, FACES, _rotation_matrix, move_permutation, parse_move
from .fit import AXES, IN_LAYER, STICKER_CENTERS, STICKER_NORMALS, STICKER_POINTS, rotvec

EVERY = 2  # frames between the moments at which a turn may be put in
MOST = 1500  # cubes kept
WITHIN = 45.0  # and only those this close to the best
ADDED = {"face": 13.0, "middle": 16.0, "cube": 18.0}  # cost of a turn put in

_SUFFIX = ("", "'", "2")
_NAMES = [(b + s, kind) for kind, bases in (("face", FACES), ("middle", "MES"), ("cube", "xyz"))
          for b in bases for s in _SUFFIX]
MOVES = np.array([move_permutation(m) for m, _ in _NAMES])
_PRICES = np.array([ADDED[kind] for _, kind in _NAMES])
# What a turn put in does to the outer layers, as seen from the centers, and
# the rotation of the centers. M turns with L, E with D, S with F.
_OUTER = {"M": (("R", 1), ("L", -1)), "E": (("U", 1), ("D", -1)), "S": (("B", 1), ("F", -1))}
_QUARTER = {(k, s): move_permutation(FACES[k] + ("" if s > 0 else "'")) for k in range(6) for s in (1, -1)}
_HASH = np.random.default_rng(1).integers(1, 2**62, (54, 6), dtype=np.int64)


@njit(cache=True, fastmath=True)
def _shares(L, R, t, layer, theta, f, ref_area, P, Cn, Nn, AX, IN):
    """(54, 6): what each sticker would add to the evidence in each color."""
    H, W = L.shape[0], L.shape[1]
    out = np.zeros((54, 6))
    M = R.copy()
    if layer >= 0:
        T = np.empty((3, 3))
        rotvec(-theta * AX[layer, 0], -theta * AX[layer, 1], -theta * AX[layer, 2], T)
        for i in range(3):
            for j in range(3):
                M[i, j] = R[i, 0] * T[0, j] + R[i, 1] * T[1, j] + R[i, 2] * T[2, j]
    npt = P.shape[1]
    for s in range(54):
        A = M if (layer >= 0 and IN[layer, s]) else R
        c = np.zeros(3)
        n = np.zeros(3)
        for a in range(3):
            c[a] = t[a]
            for b in range(3):
                c[a] += A[a, b] * Cn[s, b]
                n[a] += A[a, b] * Nn[s, b]
        facing = -(n[0] * c[0] + n[1] * c[1] + n[2] * c[2])
        if facing <= 0 or c[2] < 1:
            continue
        w = facing / c[2] * (f / c[2]) ** 2 / ref_area / npt
        for k in range(npt):
            x, y, z = t[0], t[1], t[2]
            for b in range(3):
                x += A[0, b] * P[s, k, b]
                y += A[1, b] * P[s, k, b]
                z += A[2, b] * P[s, k, b]
            ix, iy = int(f * x / z + W / 2.0), int(f * y / z + H / 2.0)
            for q in range(6):
                out[s, q] += w * (L[iy, ix, q] if 0 <= ix < W and 0 <= iy < H else -1.0)
    return out


def shares(L, h, f: float, ref_area: float) -> np.ndarray:
    """(54, 6) evidence by place and color, for the cube as held in ``h``."""
    return _shares(L, h.R, h.t, h.layer, h.theta, float(f), float(ref_area),
                   STICKER_POINTS, STICKER_CENTERS, STICKER_NORMALS, AXES, IN_LAYER)


@njit(cache=True, parallel=True)
def _sums(E, states):
    out = np.empty(len(states))
    for i in prange(len(states)):
        v = 0.0
        for s in range(54):
            v += E[s, states[i, s]]
        out[i] = v
    return out


def _distinct(states: np.ndarray, cost: np.ndarray) -> np.ndarray:
    """Indices of the cheapest entry of each state, cheapest first, as far as they are worth keeping."""
    order = np.argsort(cost, kind="stable")
    order = order[cost[order] < cost[order[0]] + WITHIN][:4 * MOST]
    key = np.zeros(len(order), dtype=np.int64)
    with np.errstate(over="ignore"):
        for s in range(54):
            key += _HASH[s, states[order, s]]
    _, first = np.unique(key, return_index=True)
    return order[np.sort(first)][:MOST]


def effect(name: str) -> tuple[tuple, np.ndarray]:
    """(quarter turns of outer layers relative to the centers, rotation of the
    centers) of a turn as named in MOVES."""
    base, n = parse_move(name)
    way, times = (-1, 1) if n == 3 else (1, n)
    if base in FACES:
        return ((FACES.index(base), way),) * times, np.eye(3)
    centers = _rotation_matrix(_NORMAL[_BASE[base][0]], -way * times)
    return tuple((FACES.index(f), way * s) for f, s in _OUTER.get(base, ())) * times, centers


def other_turns(track: list, evidence: list[np.ndarray], keep: int = 5) -> list[tuple[float, list]]:
    """Other ways through a track, best first: (cost, turns put in).

    ``track``: the poses and turns to go by, one Hyp per frame, in the order
    in which it was tracked; ``evidence``: its :func:`shares`. A turn put in is
    (index into track, name); it is made before that frame, after the turns
    the track has there. The cost is what the frames from the second on add
    to the track's, so an empty list of turns costs what the track itself did."""
    states = np.asarray(track[0].state)[None].astype(np.int64)
    cost = np.zeros(1)
    steps = []
    for i in range(1, len(track)):
        h = track[i]
        for q in h.quarters:
            states = states[:, _QUARTER[q]]
        parent, move = np.arange(len(states)), np.full(len(states), -1)
        if i % EVERY == 0:
            # Only what stays within reach after paying for the turn.
            worth = np.flatnonzero(cost < cost.min() + WITHIN - _PRICES.min())
            more = states[worth][:, MOVES].reshape(-1, 54)
            states = np.concatenate([states, more])
            cost = np.concatenate([cost, (cost[worth][:, None] + _PRICES).ravel()])
            parent = np.concatenate([parent, np.repeat(worth, len(MOVES))])
            move = np.concatenate([move, np.tile(np.arange(len(MOVES)), len(worth))])
        cost = cost - _sums(evidence[i], states) + h.price
        best = _distinct(states, cost)
        states, cost = states[best], cost[best]
        steps.append((parent[best], move[best]))
    out = []
    for j in range(min(keep, len(cost))):
        turns, k = [], j
        for i in range(len(track) - 1, 0, -1):
            parent, move = steps[i - 1]
            if move[k] >= 0:
                turns.append((i, _NAMES[move[k]][0]))
            k = parent[k]
        out.append((float(cost[j]), turns[::-1]))
    return out
