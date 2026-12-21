"""Video in, solve file out: the whole reconstruction, with no manual steps.

1. Read faces in the inspection frames (all sides are shown there) and in a
   sample of the rest, for the scramble and the video's own colors.
2. Follow the cube frame by frame from the scramble (:mod:`rubiks.follow`).
3. Turn the track into moves as the solver made them, with x/y/z rotations
   (:mod:`rubiks.handheld`).
4. Check that every move leads to the next (:mod:`rubiks.continuity`).

Nothing is filled in. If the cube is lost, the file ends there and says so.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np

from .camera import measure
from .continuity import check_continuity
from .cube import Cube
from .fit import COLORS
from .follow import Hyp, follow
from .frames import cached_frames, calibrate_colors, video_info
from .handheld import as_held, permutation, turns
from .observe import build_segments
from .scramble import reconstruct_start
from .solvefile import Move, Phase, SolveFile

INSPECTION = 30.0  # seconds searched for the scramble
LOST_FOR = 2.0  # seconds of poor match that mean the cube was lost


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def find_start(segments, t_max: float):
    """The scramble, read from the inspection views. Tries several lengths of
    inspection and keeps the state most of them agree on."""
    votes: Counter = Counter()
    score_of = {}
    for t in np.arange(3.0, t_max + 0.01, 1.0):
        state, score = reconstruct_start(segments, float(t))
        if state:
            votes[state] += 1
            score_of[state] = max(score, score_of.get(state, 0))
    if not votes:
        return None
    return max(votes, key=lambda s: (votes[s], score_of[s]))


def match_quality(track: list[Hyp], fps: float) -> np.ndarray:
    """Per frame, how well the picture backs the track over the second around
    it, from 0 (nothing) to 1 (as well as in the clear parts of this video)."""
    e = np.array([h.evidence for h in track])
    n = max(1, int(fps / 2))
    typical = np.percentile(e, 75)
    mean = np.array([e[max(0, i - n): i + n + 1].mean() for i in range(len(e))])
    return np.clip(mean / max(typical, 1e-6), 0, 1)


def lost_at(quality: np.ndarray, fps: float, level: float = 0.35) -> int | None:
    """Index where the track loses the cube for good, or None."""
    n = int(LOST_FOR * fps)
    bad = quality < level
    for i in range(len(bad) - n + 1):
        if bad[i: i + n].all():
            return i
    return None


def build_solve(track: list[Hyp], fps: float, source: dict, solver_faces_camera: bool = True) -> SolveFile:
    """Solve file from a track."""
    quality = match_quality(track, fps)
    cut = lost_at(quality, fps)
    notes = ["Reconstructed automatically from video. No move was computed to fill a gap; turns made "
             "out of the camera's sight are known from their result and have lower confidence. "
             "x, y and z are whole-cube rotations."]
    end_seen = cut is None
    if cut is not None:
        notes.append(f"The cube was lost at {track[cut].frame / fps:.1f}s, so the file stops there.")
        track, quality = track[:cut], quality[:cut]
    q_at = {h.frame: q for h, q in zip(track, quality)}
    hidden = {h.frame for h in track if len(h.quarters) and h.layer < 0}

    fixed = turns(track)
    for e in fixed:
        after = [q_at[f] for f in range(e.f0, e.f1 + int(fps / 3)) if f in q_at]
        e.seen = float(np.mean(after)) if after else 0.0
        if any(f in hidden for f in range(e.f0, e.f1 + 1)):
            e.seen *= 0.6  # the turn itself was out of sight; only its result was seen
    state = "".join(COLORS[c] for c in track[0].state)
    hold, events = as_held(track, fixed, solver_faces_camera)
    held = "".join(np.array(list(state))[permutation(hold)])
    moves = [Move(e.move, round(e.f0 / fps, 3), int(round(e.f0)), round(e.seen, 2), "tracked",
                  round((e.f1 - e.f0) / fps, 3)) for e in events]
    sf = SolveFile(start_state=held, moves=moves, source=source)
    sf.fill_states()
    first = next((i for i, e in enumerate(events) if e.move[0] not in "xyz"), len(events))
    if first:
        sf.phases.append(Phase("inspection", 0, first - 1))
    if first < len(events):
        sf.phases.append(Phase("solve", first, len(events) - 1))
    if end_seen:
        notes.append("Ends solved." if Cube(sf.end_state).is_solved() else
                     "The tracked cube is not solved at the end of the video.")
    sf.notes = " ".join(notes)
    return sf


def reconstruct(video: str | Path, out_dir: str | Path, workers: int = 4, beam: int = 90,
                solver_faces_camera: bool = True) -> SolveFile:
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n, fps = video_info(video)
    t_max = min(INSPECTION, max(3.0, n / fps / 3))
    dense = int(t_max * fps)
    wanted = sorted(set(range(0, dense, 2)) | set(range(dense, n, 12)))
    log(f"reading {video.name}: {len(wanted)} of {n} frames for colors and the scramble")
    records, fps = cached_frames(video, out_dir / "frames.pkl", wanted, workers=workers, progress=log)
    colors = calibrate_colors(records)
    start = find_start(build_segments([r for r in records if r[0] < dense], colors), t_max)
    if start is None:
        raise RuntimeError("could not read all six faces during inspection; show every face "
                           "to the camera before the first turn")
    log(f"scramble: {start}")
    setup = measure(video, records, colors)
    first = min(setup.poses)
    if first > dense:
        raise RuntimeError("the cube was not seen clearly during inspection")
    log(f"following the cube from {first / fps:.1f}s")
    track = follow(video, setup, start, first, progress=log, beam=beam)
    sf = build_solve(track, fps, {"video": video.name, "fps": fps, "frames": n}, solver_faces_camera)
    problems = sf.check() + check_continuity(sf)
    for p in problems:
        log("check: " + p)
    if not problems:
        log("check: every move leads to the next")
    log(f"{sf.turn_count()} turns, {len(sf.moves) - sf.turn_count()} rotations. {sf.notes.split('. ')[-1]}")
    return sf
