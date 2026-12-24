"""Find a cube whose stickers are known in a picture, without a first guess.

Reading single faces fails where the background has the cube's own colors, or
where glare hides the stickers' edges. A whole cube with every sticker in its
place is hard to mistake: here it is tried in many positions, where the
picture has the right colors, and the best ones are fitted properly.
"""

from __future__ import annotations

import cv2
import numpy as np

from .fit import fit_many, score_many

PLACES = 6  # most colorful places of the picture looked at
HOLDS = 2000  # ways of holding the cube tried in each
KEPT = 40  # of all those, fitted with care


def _holds(n: int) -> np.ndarray:
    """n rotations spread evenly at random."""
    q = np.random.default_rng(1).standard_normal((n, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    return np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                     2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                     2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], axis=1).reshape(-1, 3, 3)


_HOLDS = _holds(HOLDS)


def find_cube(L: np.ndarray, state: np.ndarray, f: float, ref_area: float):
    """(evidence, R, t) of the best place for this cube in a picture.
    L: evidence map of rubiks.fit; ref_area: usual area of a sticker cell."""
    h, w = L.shape[:2]
    cell = np.sqrt(ref_area)
    depth = f / cell + 1  # of the cube's middle
    color = cv2.boxFilter(np.maximum(L.max(axis=2), -1).astype(np.float32), -1, (int(4 * cell),) * 2)
    places = []
    for _ in range(PLACES):
        y, x = np.unravel_index(color.argmax(), color.shape)
        places.append(((x - w / 2) / f * depth, (y - h / 2) / f * depth, depth))
        cv2.circle(color, (int(x), int(y)), int(1.2 * cell), -9.0, -1)
    R = np.tile(_HOLDS, (len(places), 1, 1))
    t = np.repeat(np.array(places), len(_HOLDS), axis=0)
    n = len(R)
    e = score_many(L, np.broadcast_to(state, (n, 54)), R, t, np.full(n, -1), np.zeros(n), f, ref_area)
    top = np.argsort(-e)[:KEPT]
    n = len(top)
    _, e, R, t, _ = fit_many(L, np.broadcast_to(state, (n, 54)), R[top], t[top], np.full(n, -1), np.zeros(n),
                             np.zeros(n), np.zeros(n), f, ref_area, n=128, iters=12)
    best = int(np.argmax(e))
    return float(e[best]), R[best], t[best]


__all__ = ["find_cube"]
