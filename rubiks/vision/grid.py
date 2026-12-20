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
    n_junctions: int = 0  # inner sticker corners (of 4) that support the grid

    @property
    def window_certain(self) -> bool:
        """True when the 3x3 window can't be off by a row or column."""
        span = self.detected.any(axis=0).all() and self.detected.any(axis=1).all()
        return bool(span or self.n_junctions >= 3)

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


# Every face needs at least this many detected stickers (junctions alone
# also fire on wood grain and knuckles).
MIN_STICKERS_PER_FACE = 2
# ...unless all four inner junctions of the window are found: same-colored
# neighbours on a stickerless cube often merge into one blob, so a face that
# is nearly solved can show its four inner "stars" and few separate stickers.
# Largest plausible sticker pitch in pixels at 1280x720.
MAX_CELL_PX = 80.0
# Max jump in mean shape misfit between one row/column and the others.
ODD_LINE_STEP = 0.33
# A sticker fills about this fraction of its cell's side (the rest is gap).
STICKER_FILL = 0.85
# Second moments of a filled square of side 1 are 1/12 on each axis.
_UNIT_VAR = STICKER_FILL**2 / 12


def _mahalanobis(d: np.ndarray, cov: np.ndarray) -> np.ndarray:
    inv = np.linalg.inv(cov)
    return np.sqrt(np.einsum("ni,ij,nj->n", d, inv, d))


def _shape_fit(stickers: list[Sticker], a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """How well each sticker's shape matches a cell of lattice (a, b).

    Mapped into lattice coordinates, a sticker of this face is a square of
    side STICKER_FILL, so its second moments become _UNIT_VAR * I. Returns
    the worst eigenvalue ratio to that (1 is perfect, larger is worse).
    """
    A_inv = np.linalg.inv(np.column_stack([a, b]))
    out = np.empty(len(stickers))
    for k, s in enumerate(stickers):
        c = A_inv @ s.cov @ A_inv.T / _UNIT_VAR
        ev = np.linalg.eigvalsh(c)
        out[k] = max(ev[1], 1 / max(ev[0], 1e-9))
    return out


def _junction_hypotheses(J: np.ndarray, tol: float = 0.2):
    """Lattices from four junctions forming a parallelogram (a face's inner corners)."""
    out = []
    n = len(J)
    for k in range(n):
        d = J - J[k]
        dist = np.linalg.norm(d, axis=1)
        nb = [q for q in range(n) if q != k and 12 < dist[q] < 110]
        for q1, q2 in combinations(nb, 2):
            a, b = d[q1], d[q2]
            if abs(_cross(a, b)) < 1e-6:
                continue
            cos = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
            ratio = np.linalg.norm(a) / np.linalg.norm(b)
            if cos > 0.8 or not (0.3 < ratio < 3.3):
                continue
            far = J[k] + a + b
            if np.min(np.linalg.norm(J - far, axis=1)) > tol * min(np.linalg.norm(a), np.linalg.norm(b)):
                continue
            out.append((J[k] - 0.5 * (a + b), a, b))
    return out


def _window_counts(ij_int, ok, jj_int, jok):
    """Best 3x3 window: stickers at integer cells 0..2 and junctions at 0..1."""
    cand_i = set()
    cand_j = set()
    for i, j in ij_int[ok]:
        cand_i.update(range(i - 2, i + 1))
        cand_j.update(range(j - 2, j + 1))
    for i, j in jj_int[jok]:
        cand_i.update(range(i - 1, i + 1))
        cand_j.update(range(j - 1, j + 1))
    best = (-1, 0, 0, None, None)
    for i0 in cand_i:
        for j0 in cand_j:
            ins = ok & (ij_int[:, 0] >= i0) & (ij_int[:, 0] < i0 + 3) \
                & (ij_int[:, 1] >= j0) & (ij_int[:, 1] < j0 + 3)
            jin = jok & (jj_int[:, 0] >= i0) & (jj_int[:, 0] < i0 + 2) \
                & (jj_int[:, 1] >= j0) & (jj_int[:, 1] < j0 + 2)
            score = len({tuple(c) for c in ij_int[ins]}) + len({tuple(c) for c in jj_int[jin]})
            if score > best[0]:
                best = (score, i0, j0, ins, jin)
    return best


def fit_face(
    stickers: list[Sticker],
    junctions: np.ndarray | None = None,
    tol: float = 0.22,
    min_evidence: int = 4,
    max_shape_misfit: float = 1.9,
) -> FaceGrid | None:
    """Fit the single best 3x3 face to sticker and junction detections.

    Lattice hypotheses come from a sticker and two of its neighbours (found
    by Mahalanobis distance under the sticker's own shape, so tilted faces
    work) and from four junctions forming a parallelogram. A sticker only
    counts if its shape matches the lattice's cell shape, which keeps a grid
    from straddling two faces. Junctions sit at half-integer lattice points
    and pin the 3x3 window.
    """
    J = np.zeros((0, 2)) if junctions is None or len(junctions) == 0 else np.asarray(junctions, float)
    pts = np.array([s.center for s in stickers]).reshape(-1, 2)
    n = len(stickers)
    if n + len(J) < min_evidence:
        return None

    hyps = []
    for k in range(n):
        d = pts - pts[k]
        maha = _mahalanobis(d, stickers[k].cov)
        nb = [j for j in range(n) if j != k and 3.2 < maha[j] < 5.0]
        for j1, j2 in combinations(nb, 2):
            hyps.append((pts[k], d[j1], d[j2]))
    if len(J) >= 4:
        hyps += _junction_hypotheses(J)

    best = None
    best_score = 0.0
    for origin, a, b in hyps:
        if abs(_cross(a, b)) < 1e-6:
            continue
        cos = abs(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
        ratio = np.linalg.norm(a) / np.linalg.norm(b)
        if cos > 0.85 or not (0.3 < ratio < 3.3):
            continue
        if max(np.linalg.norm(a), np.linalg.norm(b)) > MAX_CELL_PX:
            continue
        if n:
            ij = _lattice_coords(pts, origin, a, b)
            ij_int = np.rint(ij).astype(int)
            err = np.linalg.norm(ij - ij_int, axis=1)
            ok = err < tol
            idx = np.flatnonzero(ok)
            if len(idx):
                misfit = _shape_fit([stickers[q] for q in idx], a, b)
                ok[idx[misfit > max_shape_misfit]] = False
        else:
            ij_int = np.zeros((0, 2), int)
            err = np.zeros(0)
            ok = np.zeros(0, bool)
        if len(J):
            jj = _lattice_coords(J, origin, a, b) - 0.5
            jj_int = np.rint(jj).astype(int)
            jok = np.linalg.norm(jj - jj_int, axis=1) < tol
        else:
            jj_int = np.zeros((0, 2), int)
            jok = np.zeros(0, bool)
        if ok.sum() + jok.sum() < min_evidence:
            continue
        score, i0, j0, ins, jin = _window_counts(ij_int, ok, jj_int, jok)
        full_star = len({tuple(c) for c in jj_int[jin]}) == 4
        if score < min_evidence or ins.sum() < (0 if full_star else MIN_STICKERS_PER_FACE):
            continue
        score = score - (0.5 * err[ins].mean() if ins.any() else 0) - 0.3 * cos
        if score > best_score:
            best_score = score
            best = (origin, a, b, i0, j0, ins, jin, ij_int, jj_int)

    if best is None:
        return None
    origin, a, b, i0, j0, ins, jin, ij_int, jj_int = best

    # Least-squares refine over stickers (integer cells) and junctions
    # (half-integer points): p = o + i*a + j*b.
    coords = [ij_int[ins] - [i0, j0], jj_int[jin] - [i0, j0] + 0.5]
    targets = [pts[ins], J[jin]]
    C = np.vstack(coords).astype(float)
    P = np.vstack(targets)
    if len(C) >= 3 and np.linalg.matrix_rank(np.column_stack([np.ones(len(C)), C])) == 3:
        A = np.column_stack([np.ones(len(C)), C[:, 0], C[:, 1]])
        coef, *_ = np.linalg.lstsq(A, P, rcond=None)
        origin, a, b = coef[0], coef[1], coef[2]
    else:
        origin = origin + i0 * a + j0 * b
    ij_rel = (ij_int[ins] - [i0, j0]).reshape(-1, 2)

    # Re-express the lattice so a points image-right and b image-down, and
    # move the origin to the new top-left cell of the 3x3 window.
    window = np.array([(i, j) for i in range(3) for j in range(3)])
    both = np.vstack([ij_rel, window])
    origin_c, a_c, b_c, both_c = _canonicalise(origin, a, b, both)
    if _cross(a_c, b_c) < 0:
        # A steeply tilted face can leave (a, b) with the opposite handedness
        # to the image axes, which would read the face mirrored. Flip b: the
        # reading is then only rotated, which the tracker handles.
        b_c = -b_c
        both_c = both_c * [1, -1]
    off = both_c[len(ij_rel):].min(axis=0)
    origin_c = origin_c + off[0] * a_c + off[1] * b_c
    ij_c = both_c[: len(ij_rel)] - off

    detected = np.zeros((3, 3), bool)
    kept = []
    cells = []
    for s, (i, j) in zip([s for s, m in zip(stickers, ins) if m], ij_c):
        if 0 <= i < 3 and 0 <= j < 3:
            detected[j, i] = True
            kept.append(s)
            cells.append((j, i))
    n_j = len({tuple(c) for c in jj_int[jin]})
    _drop_odd_line(detected, kept, cells, a_c, b_c)
    return FaceGrid(origin_c, a_c, b_c, detected, kept, n_j)


def _drop_odd_line(detected, kept, cells, a, b, max_step: float = ODD_LINE_STEP) -> None:
    """Un-detect a row or column whose stickers are shaped unlike the rest.

    When the camera looks at the edge between two faces, a grid can take two
    rows from one face and one from the other with even spacing. The odd row
    is foreshortened differently, which shows as a jump in shape misfit.
    Perspective alone changes the shape gradually across a face.
    """
    if len(kept) < 5:
        return
    mis = _shape_fit(kept, a, b)
    for axis in (0, 1):
        means = {}
        for (r, c), m in zip(cells, mis):
            means.setdefault((r, c)[axis], []).append(m)
        if len(means) < 2:
            continue
        avg = {k: float(np.mean(v)) for k, v in means.items()}
        worst = max(avg, key=avg.get)
        rest = [v for k, v in avg.items() if k != worst]
        if avg[worst] - max(rest) > max_step:
            for (r, c) in cells:
                if (r, c)[axis] == worst:
                    detected[r, c] = False


def fit_faces(stickers: list[Sticker], max_faces: int = 3,
              junctions: np.ndarray | None = None, **kw) -> list[FaceGrid]:
    """Fit up to max_faces non-overlapping faces, best first."""
    faces = []
    remaining = list(stickers)
    J = np.zeros((0, 2)) if junctions is None else np.asarray(junctions, float).reshape(-1, 2)
    for _ in range(max_faces):
        f = fit_face(remaining, J, **kw)
        if f is None:
            break
        faces.append(f)
        used = {id(s) for s in f.stickers}
        # Also drop stickers and junctions lying inside this face's footprint.
        remaining = [s for s in remaining if id(s) not in used and not _inside(f, s.center)]
        J = np.array([p for p in J if not _inside(f, p)]).reshape(-1, 2)
    return faces


def _inside(face: FaceGrid, p: np.ndarray) -> bool:
    ij = _lattice_coords(p[None], face.origin, face.a, face.b)[0]
    return bool(np.all(ij > -0.5) and np.all(ij < 2.5))
