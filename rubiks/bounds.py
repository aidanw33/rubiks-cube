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
from .scramble import consensus_faces, reconstruct_start
from .track import rotated_slots

WINDOWS = (4.0, 6.0, 9.0, 13.0, 18.0, 25.0)  # lengths of inspection tried, seconds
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
    frames = [f for f in sorted(setup.poses) if t0 <= f / fps <= t1]
    fits = [_shows(state, setup.faces[f]) for f in frames]
    for i, f in enumerate(frames):
        after = fits[i: i + 5]
        if fits[i] and sum(after) >= 0.75 * len(after) and all(sum(k) >= 6 for _, k in setup.faces[f]):
            return f
    return None


def solved_view(setup, fps: float, needed: int = 3) -> int | None:
    """Last frame with the finished cube in clear view, confirmed by others
    within a second or so."""
    done = "".join(SOLVED_COLORS[f] * 9 for f in FACES)
    frames = [f for f in sorted(setup.poses)
              if _shows(done, setup.faces[f]) and all(sum(k) >= 7 for _, k in setup.faces[f])]
    for i in range(len(frames) - 1, needed - 2, -1):
        if frames[i] - frames[i - needed + 1] <= 1.5 * fps:
            return frames[i]
    return None


__all__ = ["Scramble", "find_scramble", "first_view", "solved_view"]
