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
from .frames import calibrate_colors
from .observe import frame_faces
from .track import rotated_slots
from .video import Video
from .vision.colors import ColorModel, calibrate

_CENTERS = (POSITIONS + 0.5 * NORMALS).astype(float)
_FACE_OF = {c: f for f, c in SOLVED_COLORS.items()}
SHADED = 0.75  # of the brightness of the other face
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


def _pairs(records, colors) -> list[tuple]:
    """(frame, its two clearest faces) wherever two different faces were read."""
    out = []
    for frame, _, rec in records:
        g = frame_faces(rec, colors, with_geometry=True)[:2]
        if len(g) == 2 and g[0][0][4] != g[1][0][4]:
            out.append((frame, g))
    return out


def _fits(pose, f: float) -> bool:
    """Two faces of one cube fit together; misread ones don't."""
    return pose is not None and pose[0] < 0.08 * f / pose[2][2]


def choose_colors(records, size, parts: int = 4) -> ColorModel:
    """Color model for this video, from the frames that show the cube.

    Taken over the whole video it can go wrong when much of it shows something
    else (a room, a shirt, hands). So models of stretches of the video compete
    with it: the one wins under which the most pairs of faces fit together as
    sides of one cube. Those faces alone then give the final colors."""
    n = len(records)
    f = 0.9 * max(size)
    at = {r[0]: r[2] for r in records}

    def fitting(model):
        """(frames whose faces fit, their sampled colors)"""
        frames, samples = 0, []
        for frame, g in _pairs(records, model):
            if not _fits(pose_from_faces(g, f, size), f):
                continue
            frames += 1
            centers = [x[2] for x in g]
            samples += [x["bgr"][x["detected"]] for x in at[frame]
                        if any(np.allclose(x["origin"] + x["a"] + x["b"], c) for c in centers)]
        return frames, samples

    stretches = [(0, n)] + [(i * n // (2 * parts), (i + 2) * n // (2 * parts)) for i in range(2 * parts - 1)]
    model, frames, samples = None, -1, []
    for a, b in stretches:
        tried = calibrate_colors(records[a:b])
        found, seen = fitting(tried)
        if found > frames:
            model, frames, samples = tried, found, seen
    for _ in range(3):
        if sum(map(len, samples)) < 100:
            break
        tried = calibrate(np.vstack(samples))
        found, seen = fitting(tried)
        if found < 0.9 * frames:
            break
        model, frames, samples = tried, max(found, frames), seen
    return model


def _typical_bgr(colors: ColorModel, name: str) -> np.ndarray:
    lab = np.asarray(colors.centers_lab[colors.names.index(name)], float)
    return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8)[None, None], cv2.COLOR_LAB2BGR)[0, 0].astype(float)


def usual_depth(depths) -> float:
    """The distance most frames agree on. A median would land anywhere when
    the cube is held elsewhere for a while or many readings are wrong."""
    d = np.sort(np.asarray(depths, float))
    ends = np.searchsorted(d, d * 1.5, side="right")
    i = int(np.argmax(ends - np.arange(len(d))))
    return float(np.median(d[i: ends[i]]))


def measure(video: Video, records, colors, since: float = 0.0) -> Setup:
    """records: frame readings (rubiks.frames); colors: their ColorModel.
    ``since``: seconds; the scrambling before it may be held differently."""
    pairs = _pairs([r for r in records if r[1] >= since], colors)
    if len(pairs) < 5:
        raise RuntimeError(f"the cube was seen clearly with two faces in view in only {len(pairs)} frames")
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
    if errors[f] > 0.8 * errors[trials[0]]:
        f = trials[0]
    solved = [(fr, g, pose_from_faces(g, f, (w, h))) for fr, g in pairs]
    fitting = [s for s in solved if _fits(s[2], f)]
    if len(fitting) < 5:
        raise RuntimeError(f"could not work out the cube's position: only {len(fitting)} of {len(pairs)} "
                           "frames with two faces in view fit a cube")
    depth = usual_depth([s[2][2][2] for s in fitting])
    cell = f / depth  # pixels
    good = [s for s in fitting if 0.6 < s[2][2][2] / depth < 1.6]

    rng = np.random.default_rng(0)
    samples: list[list] = [[] for _ in COLORS]
    background = []
    keep = {s[0] for s in good[:: max(1, len(good) // 150)]}
    by_frame = {s[0]: s for s in good}
    for fr, im in video.read(sorted(keep)):
        _, g, (_, R, t) = by_frame[fr]
        small = cv2.resize(im, None, fx=IMAGE_SCALE, fy=IMAGE_SCALE, interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]
        read = []  # per face: (color, pixels) of its stickers
        for cols, known, cen, a, b in g:
            face = []
            for i in range(9):
                if known[i] and cols[i] in COLORS:
                    u, v = rng.uniform(-0.38, 0.38, (2, 40))
                    p = cen + (i % 3 - 1 + u)[:, None] * a + (i // 3 - 1 + v)[:, None] * b
                    q = (p * IMAGE_SCALE).astype(int)
                    face.append((COLORS.index(cols[i]), small[q[:, 1].clip(0, sh - 1), q[:, 0].clip(0, sw - 1)]))
            read.append(face)
        # In the shade orange is easily read as red and white as anything, so a
        # face much darker than the other teaches nothing.
        light = [np.mean([px.max(axis=1).mean() for _, px in face]) if face else 0.0 for face in read]
        for face, bright in zip(read, light):
            if bright >= SHADED * max(light):
                for c, px in face:
                    samples[c].append(px)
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
    for c, name in enumerate(COLORS):
        if len(samples[c]) < 5:
            # Hardly seen in these frames, as the first side solved often is
            # later on: start from the color model's idea of it.
            samples[c].append(np.clip(rng.normal(_typical_bgr(colors, name), 12.0, (400, 3)), 0, 255))
    model = ColorLearner([np.vstack(s) for s in samples], np.vstack(background))
    return Setup(f * IMAGE_SCALE, (cell * IMAGE_SCALE) ** 2, model, {s[0]: s[2][1:] for s in good},
                 {s[0]: [(x[0], x[1]) for x in s[1]] for s in good})
