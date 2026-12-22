"""Set-up for the tracker, measured from the video itself: how the camera
sees (focal length), first poses of the cube, and which pixel colors belong to
which sticker color.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

from .cube import FACES, NORMALS, POSITIONS, SOLVED_COLORS
from .fit import COLORS, IMAGE_SCALE, ColorLearner
from .observe import frame_faces
from .track import rotated_slots
from .video import Video

_CENTERS = (POSITIONS + 0.5 * NORMALS).astype(float)
_FACE_OF = {c: f for f, c in SOLVED_COLORS.items()}
_BOX = np.array(list(product((-1.6, 1.6), repeat=3)))


@dataclass
class Setup:
    f: float  # focal length in pixels at IMAGE_SCALE
    ref_area: float  # typical area of one sticker cell, same scale
    colors: ColorLearner  # what sticker and background pixels look like
    poses: dict[int, tuple[np.ndarray, np.ndarray]]  # frame -> (R, t)
    faces: dict[int, list[tuple[str, list[bool]]]]  # same frames: the two faces read, as (colors, known)


def pose_from_faces(faces, f: float, size) -> tuple[float, np.ndarray, np.ndarray] | None:
    """Pose from two faces read in one frame: (pixel error, R, t)."""
    w, h = size
    K = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    P2 = np.array([cen + (i % 3 - 1) * a + (i // 3 - 1) * b for _, _, cen, a, b in faces for i in range(9)])
    best = None
    for rots in product(range(4), repeat=len(faces)):
        P3 = np.concatenate([_CENTERS[rotated_slots(_FACE_OF[g[0][4]], r)] for g, r in zip(faces, rots)])
        ok, rv, tv = cv2.solvePnP(P3, P2, K, None, flags=cv2.SOLVEPNP_SQPNP)
        if not ok or tv[2, 0] <= 0:
            continue
        p, _ = cv2.projectPoints(P3, rv, tv, K, None)
        e = float(np.sqrt(((p[:, 0] - P2) ** 2).sum(axis=1).mean()))
        if best is None or e < best[0]:
            best = (e, cv2.Rodrigues(rv)[0], tv[:, 0])
    return best


def measure(video: Video, records, colors) -> Setup:
    """records: frame readings (rubiks.frames); colors: their ColorModel."""
    pairs = []
    for frame, _, rec in records:
        g = [x for x in frame_faces(rec, colors, with_geometry=True)][:2]
        if len(g) == 2 and g[0][0][4] != g[1][0][4]:
            pairs.append((frame, g))
    if len(pairs) < 5:
        raise RuntimeError("the cube was never seen clearly with two faces in view")
    w, h = video.size
    step = max(1, len(pairs) // 60)
    trials = [max(w, h) * k for k in (0.9, 0.6, 0.75, 1.2, 1.6, 2.2)]

    def error(f):
        es = [pose_from_faces(g, f, (w, h)) for _, g in pairs[::step]]
        return np.median([e[0] if e else 99.0 for e in es])

    # Small faces hardly tell focal lengths apart, so a phone's usual one stands
    # unless another is clearly better.
    errors = {k: error(k) for k in trials}
    f = min(trials, key=errors.get)
    if errors[f] > 0.92 * errors[trials[0]]:
        f = trials[0]
    solved = [(fr, g, pose_from_faces(g, f, (w, h))) for fr, g in pairs]
    solved = [s for s in solved if s[2]]
    depth = float(np.median([s[2][2][2] for s in solved]))
    cell = f / depth  # pixels
    good = [s for s in solved if s[2][0] < 0.08 * cell and 0.75 < s[2][2][2] / depth < 1.3]
    if len(good) < 5:
        raise RuntimeError("could not work out the cube's position in enough frames")

    rng = np.random.default_rng(0)
    samples: list[list] = [[] for _ in COLORS]
    background = []
    keep = {s[0] for s in good[:: max(1, len(good) // 150)]}
    by_frame = {s[0]: s for s in good}
    for fr, im in video.read(sorted(keep)):
        _, g, (_, R, t) = by_frame[fr]
        small = cv2.resize(im, None, fx=IMAGE_SCALE, fy=IMAGE_SCALE, interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        for cols, known, cen, a, b in g:
            for i in range(9):
                if known[i] and cols[i] in COLORS:
                    u, v = rng.uniform(-0.38, 0.38, (2, 40))
                    p = cen + (i % 3 - 1 + u)[:, None] * a + (i // 3 - 1 + v)[:, None] * b
                    q = (p * IMAGE_SCALE).astype(int)
                    samples[COLORS.index(cols[i])].append(
                        small[q[:, 1].clip(0, sh - 1), q[:, 0].clip(0, sw - 1)])
        V = _BOX @ R.T + t
        v = (V[:, :2] / V[:, 2:] * f + [w / 2, h / 2]) * IMAGE_SCALE
        mask = np.zeros((sh, sw), np.uint8)
        cv2.fillConvexPoly(mask, cv2.convexHull(v.astype(np.int32)), 1)
        mask = cv2.dilate(mask, np.ones((7, 7)))
        ys, xs = np.nonzero(mask == 0)
        c = v.mean(axis=0)
        near = np.flatnonzero(np.hypot(xs - c[0], ys - c[1]) < 5 * cell * IMAGE_SCALE)
        # Mostly hands and whatever else is close to the cube.
        for idx, n in ((near, 3000), (np.arange(len(ys)), 1500)):
            if len(idx):
                pick = rng.choice(idx, n)
                background.append(small[ys[pick], xs[pick]])
    if any(not s for s in samples):
        raise RuntimeError("not all six colors were seen")
    model = ColorLearner([np.vstack(s) for s in samples], np.vstack(background))
    return Setup(f * IMAGE_SCALE, (cell * IMAGE_SCALE) ** 2, model, {s[0]: s[2][1:] for s in good},
                 {s[0]: [(x[0], x[1]) for x in s[1]] for s in good})
