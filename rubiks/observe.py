"""Group per-frame face readings into observations of a rigid cube.

Between turns the cube is a rigid object: it can be rotated in the hands,
but the colors on each face only change when a layer turns. A *segment* is
a run of frames in which every face reading agrees (up to an in-plane
rotation, allowing one misread cell) with what earlier frames of the same
segment showed for that face. A reading that disagrees means a turn
happened, and starts a new segment.

Only face grids whose detected stickers span all three rows and columns are
used: with fewer, the 3x3 window can slide by one row onto the
neighbouring face.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np

from .keyframes import rotate_reading
from .vision.colors import ColorModel


@dataclass
class FaceObs:
    colors: str
    known: list[bool]
    n: int = 1

    def text(self) -> str:
        c = "".join(ch if k else "?" for ch, k in zip(self.colors, self.known))
        return f"{c[0:3]}/{c[3:6]}/{c[6:9]}"


@dataclass
class Segment:
    start_frame: int
    end_frame: int
    t0: float
    t1: float
    faces: dict[str, FaceObs] = field(default_factory=dict)  # center color -> obs
    n_frames: int = 0
    # (color A, side of A in A's segment orientation, color B): face B was
    # seen touching that side of face A in the same frame.
    adjacent: set = field(default_factory=set)

    def __str__(self) -> str:
        fs = " ".join(f"[{c}]{o.text()}x{o.n}" for c, o in self.faces.items())
        return f"{self.t0:7.2f}-{self.t1:6.2f}s {fs}"


def _full_span(detected: np.ndarray) -> bool:
    return bool(detected.any(axis=0).all() and detected.any(axis=1).all())


def frame_faces(rec: list[dict], model: ColorModel, min_conf: float = 0.25,
                min_detected: int = 3, fill_conf: float = 0.45,
                with_geometry: bool = False) -> list[tuple]:
    """Classified, trustworthy faces of one frame: (9 colors, known mask).

    A face is used only when its 3x3 window is certain (detected stickers
    span all rows and columns, or three or more inner junctions pin it).
    Cells with a detected sticker are known when the color is confident.
    Cells without one (often a finger) are known only when the color is very
    confident and not white, since skin reads as white.
    """
    out = []
    for f in rec:
        det = f["detected"]
        certain = f.get("certain", _full_span(det))
        # A window pinned by all four inner junctions needs no stickers.
        if (det.sum() < min_detected and f.get("nj", 0) < 4) or not certain:
            continue
        letters, conf = model.classify(f["bgr"])
        if conf[1, 1] < min_conf:
            continue
        colors = "".join(letters.ravel())
        c, d = conf.ravel(), det.ravel()
        known = [(d[i] and c[i] >= min_conf) or (not d[i] and c[i] >= fill_conf and colors[i] != "W")
                 for i in range(9)]
        known[4] = True
        if with_geometry:
            center = f["origin"] + f["a"] + f["b"]
            out.append((colors, known, center, f["a"], f["b"]))
        else:
            out.append((colors, known))
    return out


SIDE_CELLS = (1, 5, 7, 3)  # middle cell of the top, right, bottom, left side


def side_towards(center, a, b, other_center) -> int:
    """Which side of a face (0 top, 1 right, 2 bottom, 3 left in the reading's
    orientation) faces another face's centre."""
    va, vb = np.linalg.solve(np.column_stack([a, b]), np.asarray(other_center) - center)
    if abs(va) > abs(vb):
        return 1 if va > 0 else 3
    return 2 if vb > 0 else 0


def _compare(ref: FaceObs, colors: str, known: list[bool]) -> tuple[int, int, int]:
    """Best rotation k of (colors, known) onto ref: (k, mismatches, overlap)."""
    best = None
    kn = np.array(known).reshape(3, 3)
    for k in range(4):
        rc = rotate_reading(colors, k)
        rk = np.rot90(kn, -k).ravel()
        both = [i for i in range(9) if rk[i] and ref.known[i]]
        miss = sum(rc[i] != ref.colors[i] for i in both)
        cand = (miss, -len(both), k)
        if best is None or cand < best:
            best = cand
    return best[2], best[0], -best[1]


def build_segments(
    frames: list[tuple[int, float, list[dict]]],
    model: ColorModel,
    max_frame_gap: int = 4,
    min_frames: int = 2,
) -> list[Segment]:
    segments: list[Segment] = []
    cur: Segment | None = None
    votes: dict[str, list[Counter]] = {}
    last_frame = -10**9

    def close():
        nonlocal cur
        if cur and cur.n_frames >= min_frames:
            for c, obs in cur.faces.items():
                cols, known = [], []
                for i, v in enumerate(votes[c]):
                    if v:
                        letter, n = v.most_common(1)[0]
                        cols.append(letter)
                        known.append(n >= max(1, 0.6 * sum(v.values())))
                    else:
                        cols.append("?")
                        known.append(False)
                obs.colors, obs.known = "".join(cols), known
            segments.append(cur)
        cur = None

    for frame, t, rec in frames:
        geo = frame_faces(rec, model, with_geometry=True)
        if not geo:
            continue
        faces = [(g[0], g[1]) for g in geo]
        if cur is not None and frame - last_frame > max_frame_gap:
            close()
        if cur is not None:
            consistent, conflict = [], False
            for colors, known in faces:
                c = colors[4]
                if c in cur.faces:
                    k, miss, overlap = _compare(cur.faces[c], colors, known)
                    if miss > 1 or overlap < 4:
                        conflict = True
                    else:
                        consistent.append((colors, known, k))
            # New faces only join if another face in the same frame confirms
            # that no turn happened since the segment's earlier frames.
            if conflict or not consistent:
                close()
        if cur is None:
            cur = Segment(frame, frame, t, t)
            votes = {}
        ks = {}
        for colors, known in faces:
            c = colors[4]
            if c in cur.faces:
                k, _, _ = _compare(cur.faces[c], colors, known)
            else:
                cur.faces[c] = FaceObs(colors, list(known), 0)
                votes[c] = [Counter() for _ in range(9)]
                k = 0
            ks[c] = k
            rc = rotate_reading(colors, k)
            rk = np.rot90(np.array(known).reshape(3, 3), -k).ravel()
            obs = cur.faces[c]
            obs.n += 1
            for i in range(9):
                if rk[i]:
                    votes[c][i][rc[i]] += 1
                    if not obs.known[i]:
                        obs.colors = obs.colors[:i] + rc[i] + obs.colors[i + 1:]
                        obs.known[i] = True
        # Faces seen together: record which side of each touches the other.
        for i, (ca, _, cen_a, a_a, b_a) in enumerate(geo):
            for j, (cb, _, cen_b, _, _) in enumerate(geo):
                if i == j or ca[4] == cb[4] or ca[4] not in ks:
                    continue
                side = side_towards(cen_a, a_a, b_a, cen_b)
                cur.adjacent.add((ca[4], (side + ks[ca[4]]) % 4, cb[4]))
        cur.end_frame, cur.t1 = frame, t
        cur.n_frames += 1
        last_frame = frame
    close()
    return segments
