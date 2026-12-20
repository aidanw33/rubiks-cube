"""Fit 3x3 face grids to sticker detections.

A visible face is a 3x3 lattice: centre(i, j) ~= origin + i*a + j*b, where a
and b are the image vectors from one sticker to its right and lower
neighbours. We try lattice hypotheses built from pairs of neighbouring
stickers, keep the one whose 3x3 window explains the most detections, refine
it by least squares and repeat for further faces with the remaining stickers.

Missing cells (a finger over a sticker, a missed gap) are filled in from the
fitted lattice, so each face always reports nine cell centres plus a mask of
which cells were actually detected.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np

from .stickers import Sticker


@dataclass
class FaceGrid:
    origin: np.ndarray  # image position of cell (0, 0) = top-left
    a: np.ndarray  # step to the next column
    b: np.ndarray  # step to the next row
    detected: np.ndarray  # (3, 3) bool, a sticker was found in that cell
    stickers: list[Sticker] = field(default_factory=list)

    def cell_center(self, row: int, col: int) -> np.ndarray:
        return self.origin + col * self.a + row * self.b

    def centers(self) -> np.ndarray:
        """(3, 3, 2) array of cell centres."""
        return np.array([[self.cell_center(r, c) for c in range(3)] for r in range(3)])

    @property
    def center(self) -> np.ndarray:
        return self.cell_center(1, 1)

    @property
    def cell_size(self) -> float:
        return float(np.sqrt(abs(_cross(self.a, self.b))))

    def corners(self) -> np.ndarray:
        """Outer corners of the face, clockwise from top-left."""
        o = self.origin - 0.5 * (self.a + self.b)
        return np.array([o, o + 3 * self.a, o + 3 * self.a + 3 * self.b, o + 3 * self.b])

    @property
    def n_detected(self) -> int:
        return int(self.detected.sum())


def _cross(a: np.ndarray, b: np.ndarray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _lattice_coords(pts: np.ndarray, origin, a, b) -> np.ndarray:
    M = np.column_stack([a, b])
    return np.linalg.solve(M, (pts - origin).T).T


def _canonicalise(origin, a, b, ij):
    """Make a point roughly image-right and b image-down; re-index cells."""
    # Pick the basis vector closer to horizontal as a.
    if abs(a[0]) < abs(b[0]):
        a, b = b, a
        ij = ij[:, ::-1]
    if a[0] < 0:
        a = -a
        ij = ij * [-1, 1]
    if b[1] < 0:
        b = -b
        ij = ij * [1, -1]
    return origin, a, b, ij


def _best_window(ij_int: np.ndarray) -> tuple[int, int, np.ndarray]:
    """Choose the 3x3 window of lattice cells that holds the most points."""
    best = (0, 0, np.zeros(len(ij_int), bool))
    for i0 in range(ij_int[:, 0].min() - 2, ij_int[:, 0].max() + 1):
        for j0 in range(ij_int[:, 1].min() - 2, ij_int[:, 1].max() + 1):
            inside = (
                (ij_int[:, 0] >= i0) & (ij_int[:, 0] < i0 + 3)
                & (ij_int[:, 1] >= j0) & (ij_int[:, 1] < j0 + 3)
            )
            if inside.sum() > best[2].sum():
                best = (i0, j0, inside)
    return best


def fit_face(
    stickers: list[Sticker],
    tol: float = 0.22,
    min_stickers: int = 4,
) -> FaceGrid | None:
    """Fit the single best 3x3 face to the given stickers."""
    if len(stickers) < min_stickers:
        return None
    pts = np.array([s.center for s in stickers])
    sizes = np.array([s.size for s in stickers])
    n = len(stickers)

    best = None
    best_score = 0.0
    for k in range(n):
        d = pts - pts[k]
        dist = np.linalg.norm(d, axis=1)
        nb = [j for j in range(n) if j != k and 0.9 * sizes[k] < dist[j] < 1.55 * sizes[k]
              and 0.6 < sizes[j] / sizes[k] < 1.6]
        for j1, j2 in combinations(nb, 2):
            a, b = d[j1], d[j2]
            cos = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
            ratio = np.linalg.norm(a) / np.linalg.norm(b)
            if cos > 0.55 or not (0.55 < ratio < 1.8):
                continue
            ij = _lattice_coords(pts, pts[k], a, b)
            ij_int = np.rint(ij).astype(int)
            err = np.linalg.norm(ij - ij_int, axis=1)
            ok = err < tol
            if ok.sum() < min_stickers:
                continue
            cell = np.sqrt(abs(_cross(a, b)))
            ok &= (sizes > 0.5 * cell) & (sizes < 1.25 * cell)
            if ok.sum() < min_stickers:
                continue
            i0, j0, win = _best_window(ij_int[ok])
            inside = np.zeros(n, bool)
            inside[np.flatnonzero(ok)[win]] = True
            # Distinct cells only.
            cells = {tuple(c) for c in ij_int[inside]}
            # Prefer square, unskewed lattices; a diagonal lattice can explain
            # a checkerboard of stickers almost as well as the true one.
            score = len(cells) - 0.5 * err[inside].mean() - 1.5 * cos - 0.5 * abs(np.log(ratio))
            if score > best_score:
                best_score = score
                best = (pts[k], a, b, i0, j0, inside, ij_int)

    if best is None or best_score < min_stickers - 0.5:
        return None
    origin, a, b, i0, j0, inside, ij_int = best

    # Least-squares refine: p = o + i*a + j*b over the inliers.
    ij_rel = ij_int[inside] - [i0, j0]
    A = np.column_stack([np.ones(len(ij_rel)), ij_rel[:, 0], ij_rel[:, 1]])
    coef, *_ = np.linalg.lstsq(A, pts[inside], rcond=None)
    origin, a, b = coef[0], coef[1], coef[2]

    # Re-express the lattice so a points image-right and b image-down, and
    # move the origin to the new top-left cell of the 3x3 window.
    window = np.array([(i, j) for i in range(3) for j in range(3)])
    both = np.vstack([ij_rel, window])
    origin_c, a_c, b_c, both_c = _canonicalise(origin, a, b, both)
    off = both_c[len(ij_rel):].min(axis=0)
    origin_c = origin_c + off[0] * a_c + off[1] * b_c
    ij_c = both_c[: len(ij_rel)] - off

    detected = np.zeros((3, 3), bool)
    kept = []
    for s, (i, j) in zip([s for s, m in zip(stickers, inside) if m], ij_c):
        if 0 <= i < 3 and 0 <= j < 3:
            detected[j, i] = True
            kept.append(s)
    return FaceGrid(origin_c, a_c, b_c, detected, kept)


def fit_faces(stickers: list[Sticker], max_faces: int = 3, **kw) -> list[FaceGrid]:
    """Fit up to max_faces non-overlapping faces, best first."""
    faces = []
    remaining = list(stickers)
    for _ in range(max_faces):
        f = fit_face(remaining, **kw)
        if f is None:
            break
        faces.append(f)
        used = {id(s) for s in f.stickers}
        # Also drop stickers lying inside this face's footprint.
        remaining = [s for s in remaining if id(s) not in used and not _inside(f, s.center)]
    return faces


def _inside(face: FaceGrid, p: np.ndarray) -> bool:
    ij = _lattice_coords(p[None], face.origin, face.a, face.b)[0]
    return bool(np.all(ij > -0.5) and np.all(ij < 2.5))
