"""Video in, solve file out: the whole reconstruction, with no manual steps.

1. Read faces in a sample of the frames, for the scramble, the solved cube at
   the end and the video's own colors (:mod:`rubiks.bounds`).
2. Follow the cube frame by frame from the scramble until it is solved
   (:mod:`rubiks.follow`). If that loses the cube, or the scramble was never
   shown, follow it backward from the solved cube too.
3. Look again at the hard stretches with what was learned (:mod:`rubiks.refine`).
4. Turn the track into moves as the solver made them, with x/y/z rotations
   (:mod:`rubiks.handheld`).
5. Check that every move leads to the next (:mod:`rubiks.continuity`).

Nothing is filled in. If the cube is lost, the file ends there and says so.
"""

from __future__ import annotations

import pickle
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .bounds import find_scramble, first_view, solved_view
from .camera import choose_colors, measure
from .continuity import check_continuity
from .cube import Cube
from .fit import COLORS
from .follow import SAME_HOLD, SETTLE, Hyp, _is_solved, follow
from .frames import cached_frames
from .handheld import as_held, permutation, turns
from .observe import build_segments
from .refine import drop_needless_turns, refine
from .solvefile import Move, Phase, SolveFile
from .video import Video

READ_EVERY = 3  # one frame in this many is read for colors, the scramble and the solved cube
TRACK_FIELDS = ("frame", "state", "R", "t", "layer", "theta", "evidence", "quarters", "hidden", "price")
CALM = 1.0  # seconds the cube must be in clear view, unturned, to count as the inspection
PAUSE = 3.0  # seconds without a turn that can be the inspection
SOLVED = Cube().state
LOST_FOR = 2.0  # seconds of poor match that mean the cube was lost


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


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


def build_solve(track: list[Hyp], fps: float, source: dict, solver_faces_camera: bool = True,
                stride: int = 1) -> SolveFile:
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
    hidden = {h.frame for h in track if h.hidden}

    fixed = turns(track)
    for e in fixed:
        after = [q_at[f] for f in range(e.f0, e.f1 + int(fps / 3)) if f in q_at]
        e.seen = float(np.mean(after)) if after else 0.0
        if any(f in hidden for f in range(e.f0, e.f1 + 1)):
            e.seen *= 0.6  # the turn itself was out of sight; only its result was seen
    state = "".join(COLORS[c] for c in track[0].state)
    hold, events = as_held(track, fixed, solver_faces_camera)
    held = "".join(np.array(list(state))[permutation(hold)])
    moves = [Move(e.move, round(e.f0 / fps, 3), int(round(e.f0 * stride)), round(e.seen, 2), "tracked",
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


def is_whole(track: list[Hyp], fps: float) -> bool:
    """Was the cube followed all the way to solved?"""
    return lost_at(match_quality(track, fps), fps) is None and _is_solved(track[-1].state)


def join(forward: list[Hyp], backward: list[Hyp], fps: float) -> list[Hyp] | None:
    """One track from two that lose the cube at different times: forward up to
    a frame where both agree on the cube and how it is held, backward from
    there. None if they never agree."""
    behind = {h.frame: i for i, h in enumerate(backward)}
    meet = [(i, behind[h.frame]) for i, h in enumerate(forward) if h.frame in behind]
    meet = [(i, j) for i, j in meet
            if (forward[i].state == backward[j].state).all() and np.vdot(forward[i].R, backward[j].R) > SAME_HOLD
            and abs(forward[i].theta) < SETTLE and abs(backward[j].theta) < SETTLE]
    if not meet:
        return None
    before = np.cumsum([h.evidence for h in forward])
    after = np.cumsum([h.evidence for h in backward][::-1])[::-1]
    i, j = max(meet, key=lambda m: before[m[0]] + after[m[1]])
    joined = forward[: i + 1] + backward[j + 1:]
    return joined if lost_at(match_quality(joined, fps), fps) is None else None


def from_inspection(track: list[Hyp], fps: float) -> list[Hyp]:
    """Drop what comes before the solve, such as the scrambling, when the
    inspection could not be read: it is the longest wait without a turn."""
    turned = [i for i, h in enumerate(track) if h.quarters]
    edges = [0, *turned]
    waits = [(b - a, a) for a, b in zip(edges, edges[1:])]
    if not waits or max(waits)[0] < PAUSE * fps:
        return track
    longest = max(w for w, _ in waits)
    # Of equally long waits, the first: beginners stop to think later on too.
    at = next(a for w, a in waits if w >= 0.9 * longest)
    return track[at + 1:] if at else track


def reconstruct(video: str | Path, out_dir: str | Path, workers: int = 4, beam: int = 90,
                solver_faces_camera: bool = True) -> SolveFile:
    path, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    video = Video(path)
    fps = video.fps
    wanted = list(range(0, video.n, READ_EVERY))
    log(f"reading {path.name}: {len(wanted)} frames for colors, the scramble and the solved cube")
    records, _ = cached_frames(path, out_dir / "frames.pkl", wanted, workers=workers, progress=log)
    colors = choose_colors(records, video.size)
    scramble = find_scramble(build_segments(records, colors))
    setup = measure(video, records, colors, since=scramble.t0 if scramble else 0.0)
    first = first_view(setup, scramble.state, scramble.t0, scramble.t1, fps) if scramble else None
    solved = solved_view(video, setup)
    if first is None and solved is None:
        raise RuntimeError("found neither the scramble nor the solved cube: show all six faces before "
                           "the first turn, or hold the solved cube still at the end")

    track = None
    if first is not None:
        log(f"scramble: {scramble.state}")
        log(f"following the cube from {first / fps:.1f}s")
        track = follow(video, setup, scramble.state, first, progress=log, beam=beam)
    else:
        log("the scramble could not be read, so it will be worked out from the solved cube")
    if solved is not None and solved > (first or 0) and not (track and is_whole(track, fps)):
        if track:
            log("the cube was lost on the way to solved; following it back from the solved cube too")
        back = follow(video, setup, SOLVED, solved, first or 0, progress=log, beam=beam)
        track = _best_of(track, back, fps)
    lost = lost_at(match_quality(track, fps), fps)
    good = refine(video, setup, track[:lost], beam=2 * beam, progress=log)
    track = drop_needless_turns(video, setup, good, progress=log) + (track[lost:] if lost else [])
    save_track(track, out_dir / "track.pkl")
    source = {"video": path.name, "fps": video.source_fps, "frames": video.source_frames}
    sf = build_solve(track, fps, source, solver_faces_camera, video.stride)
    problems = sf.check() + check_continuity(sf)
    for p in problems:
        log("check: " + p)
    if not problems:
        log("check: every move leads to the next")
    log(f"{sf.turn_count()} turns, {len(sf.moves) - sf.turn_count()} rotations. {sf.notes.split('. ')[-1]}")
    return sf


def save_track(track: list[Hyp], path: Path) -> None:
    """The cube in every frame, for looking into a solve that went wrong."""
    with open(path, "wb") as fh:
        pickle.dump([{k: getattr(h, k) for k in TRACK_FIELDS} for h in track], fh)


def from_first_sight(track: list[Hyp], fps: float) -> list[Hyp] | None:
    """A backward track without the time before the cube came into the
    picture. None if the cube was in the middle of the solve there, which
    means it was lost rather than not there yet."""
    quality = match_quality(track, fps)
    if lost_at(quality, fps) is None:
        return track
    n = int(LOST_FOR * fps)
    bad = quality < 0.35
    lost = max(i for i in range(len(bad) - n + 1) if bad[i: i + n].all()) + n
    typical = np.percentile([h.evidence for h in track], 75)
    # The average over the second around it lags behind: start at a clear frame.
    clear = [i for i in range(lost, len(track)) if track[i].evidence > 0.6 * typical]
    if not clear:
        return None
    seen = track[clear[0]:]
    first_turn = next((i for i, h in enumerate(seen) if i and h.quarters), len(seen))
    # A turn "seen" while the cube came in is only the picture settling.
    while first_turn < CALM * fps and seen[first_turn].frame - seen[0].frame < CALM * fps / 2:
        seen = seen[first_turn:]
        first_turn = next((i for i, h in enumerate(seen) if i and h.quarters), len(seen))
        if seen[0].frame - track[clear[0]].frame > CALM * fps:
            return None
    if first_turn < CALM * fps:
        return None
    # What turned on the way into the first frame is before the start.
    return [replace(seen[0], quarters=(), hidden=False), *seen[1:]]


def _best_of(forward: list[Hyp] | None, back: list[Hyp], fps: float) -> list[Hyp]:
    if forward:
        joined = join(forward, back, fps)
        if joined:
            return joined
    back = from_first_sight(back, fps) or back
    quality = match_quality(back, fps)
    if lost_at(quality, fps) is None and (not forward or (back[0].state == forward[0].state).all()):
        return back if forward else from_inspection(back, fps)
    if forward:
        return forward  # as far as it goes
    lost = lost_at(quality[::-1], fps)
    raise RuntimeError(f"following the cube back from solved, it was lost at {back[-1 - lost].frame / fps:.1f}s, "
                       "and the scramble could not be read. Show all six faces before the first turn")
