"""Where in a video the solve starts and ends.

A video may show anything before the solve, such as the cube being scrambled,
and anything after it. The solve starts from the *inspection*: a stretch where
all six faces are shown and every view of them agrees. While a cube is being
turned, no six faces agree for long.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from .cube import FACES, SOLVED_COLORS, Cube
from .find import find_cube
from .fit import COLORS, fit_many, score, shrink
from .scramble import consensus_faces, reconstruct_start
from .track import rotated_slots

WINDOWS = (4.0, 6.0, 9.0, 13.0, 18.0, 25.0)  # lengths of inspection tried, seconds
SEARCH_EVERY = 3  # frames, when looking for the whole solved cube
FOUND = 15.0  # evidence it must have
AGREE = 0.75  # share of the views in the inspection that must show the same six faces


@dataclass
class Scramble:
    state: str
    t0: float  # stretch of the video in which it was seen
    t1: float


def find_scramble(segments) -> Scramble | None:
    """The state the solve starts from, and when it was shown. The start of
    the video counts even if the views are poor; anything later must agree."""
    if not segments:
        return None
    support: dict[str, float] = defaultdict(float)
    where: dict[str, tuple[float, float]] = {}
    end = segments[-1].t1
    for a in np.arange(np.floor(segments[0].t0), end, 1.0):
        for length in WINDOWS:
            part = [s for s in segments if s.t0 >= a and s.t1 <= a + length]
            chosen, _ = consensus_faces(part, end)
            if len(chosen) < 6 or a + length > end + max(WINDOWS):
                continue
            views = sum(fo.n for s in part for fo in s.faces.values() if all(fo.known))
            agree = sum(n for _, n in chosen.values())
            if agree < AGREE * views:
                continue
            state, score = reconstruct_start(part, end)
            if not state or Cube(state).is_solved():
                continue
            support[state] += agree * (1 + score)
            t0, t1 = where.get(state, (a, a + length))
            where[state] = (min(t0, a), max(t1, a + length))
    if not support:
        return None
    best = max(support, key=support.get)
    return Scramble(best, *where[best])


def _shows(state: str, faces) -> bool:
    """Do these face readings match the state (in any rotation)?"""
    for colors, known in faces:
        face = next(f for f, c in SOLVED_COLORS.items() if c == colors[4])
        if not any(all(not k or state[s] == c for s, c, k in zip(rotated_slots(face, r), colors, known))
                   for r in range(4)):
            return False
    return True


def first_view(setup, state: str, t0: float, t1: float, fps: float) -> int | None:
    """First frame in t0..t1 that shows the state clearly and is followed by
    others that do too, so a scramble that happens to share two faces with it
    is not mistaken for it."""
    frames = [f for f in sorted(setup.faces) if t0 <= f / fps <= t1]
    fits = [_shows(state, setup.faces[f]) for f in frames]
    for i, f in enumerate(frames):
        after = fits[i: i + 5]
        if fits[i] and sum(after) >= 0.75 * len(after) and all(sum(k) >= 6 for _, k in setup.faces[f]):
            return f
    return None


def _could_show(state: str, faces, misread: int = 2) -> bool:
    """Do the readings match the state but for a few stickers?"""
    wrong = 0
    for colors, known in faces:
        face = next(f for f, c in SOLVED_COLORS.items() if c == colors[4])
        wrong += min(sum(k and state[s] != c for s, c, k in zip(rotated_slots(face, r), colors, known))
                     for r in range(4))
    return wrong <= misread


def looks_like(state: str, setup, pixels, image, R, t, second: int = 3) -> bool:
    """Is every sticker of the state in the picture, on at least two faces?
    Looks at the pixels where the stickers would be; covered ones don't count.
    ``second``: stickers to be seen on the second face."""
    L = pixels.evidence(shrink(image))
    colors = np.array([COLORS.index(c) for c in state])
    fitted = fit_many(L, [colors], [R], [t], [-1], [0.0], [0.0], [0], setup.f, setup.ref_area, n=160, iters=10)
    R, t = fitted[2][0], fitted[3][0]
    weight = score(np.ones_like(L), colors, R, t, -1, 0.0, setup.f, setup.ref_area)[1]
    seen = weight > 0.25
    each = np.array([score(L, np.full(54, c), R, t, -1, 0.0, setup.f, setup.ref_area)[1] for c in range(6)])
    each = each / np.maximum(weight, 1e-9)
    clear = seen & (each.max(axis=0) > 1.0)
    right = clear & (each.argmax(axis=0) == colors)
    per_face = right.reshape(6, 9).sum(axis=1)
    return bool((clear == right).all() and np.sort(per_face)[-2] >= second and per_face.max() >= 6)


def solved_view(video, setup, needed: int = 2, tries: int = 60) -> int | None:
    """Last frame with the finished cube in clear view, confirmed by another
    within a second or so. Its pose is in setup.poses."""
    done = "".join(SOLVED_COLORS[f] * 9 for f in FACES)
    frames = [f for f in sorted(setup.faces) if _could_show(done, setup.faces[f])][-tries:]
    pixels = setup.colors.model()
    shown = [f for f, image in video.read(frames) if looks_like(done, setup, pixels, image, *setup.poses[f])]
    last = _last_confirmed(shown, needed, 1.5 * video.fps)
    if last is not None:
        return last
    # No luck with the faces that could be read, so look for the whole cube.
    # Nothing else speaks for it here, and with two layers done a cube looks
    # solved from many sides, so two faces have to be in nearly full view.
    state = np.array([COLORS.index(c) for c in done])
    shown = []
    for f, image in video.read(range(0, video.n, SEARCH_EVERY)):
        evidence, R, t = find_cube(pixels.evidence(shrink(image)), state, setup.f, setup.ref_area)
        if evidence > FOUND and looks_like(done, setup, pixels, image, R, t, second=7):
            shown.append(f)
            setup.poses[f] = (R, t)
    return _last_confirmed(shown, needed, 1.5 * video.fps)


def _last_confirmed(frames: list[int], needed: int, within: float) -> int | None:
    for i in range(len(frames) - 1, needed - 2, -1):
        if frames[i] - frames[i - needed + 1] <= within:
            return frames[i]
    return None


__all__ = ["Scramble", "find_scramble", "first_view", "solved_view"]
