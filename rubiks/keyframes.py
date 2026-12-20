"""Turn per-frame face readings into a short list of trustworthy keyframes.

A keyframe is a run of consecutive frames that show the same cube face
(identified by its center color) with the same 9 colors, up to an in-plane
rotation. The grid fitter's notion of "up" flips by 90 degrees when the cube
is held near 45 degrees, so frames in a run are rotated to agree with the
run's first frame before their colors are combined by a per-cell vote.

The keyframe's colors stay in the image's frame: which of the four in-plane
rotations maps them onto the cube face is left to the move search.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np

from .vision.reader import FrameReading


def rotate_reading(colors: str, k: int) -> str:
    """Rotate a 9-letter row-major face reading by k quarter turns clockwise."""
    g = np.array(list(colors)).reshape(3, 3)
    return "".join(np.rot90(g, -k).ravel())


def _match_rotation(ref: str, colors: str) -> tuple[int, int]:
    """Return (k, mismatches) for the rotation of colors closest to ref."""
    best = min(range(4), key=lambda k: sum(a != b for a, b in zip(ref, rotate_reading(colors, k))))
    return best, sum(a != b for a, b in zip(ref, rotate_reading(colors, best)))


@dataclass
class Keyframe:
    face_color: str  # center color, names the cube face
    colors: str  # 9 letters, image orientation of the run's first frame
    known: list[bool]  # cells trusted after voting
    start_frame: int
    end_frame: int
    t0: float
    t1: float
    n_frames: int

    def __str__(self) -> str:
        c = "".join(ch if k else "?" for ch, k in zip(self.colors, self.known))
        return (f"{self.t0:6.2f}-{self.t1:5.2f}s [{self.face_color}] "
                f"{c[0:3]}/{c[3:6]}/{c[6:9]} ({self.n_frames} frames)")


def extract_keyframes(
    readings: list[FrameReading],
    min_frames: int = 3,
    min_detected: int = 6,
    min_cell_conf: float = 0.3,
    max_mismatch: int = 1,
    min_vote: float = 0.7,
) -> list[Keyframe]:
    # Per frame, pick the best face whose center cell was read confidently.
    frames = []
    for fr in readings:
        best = None
        for f in fr.faces:
            if f.n_detected < min_detected or f.confidence[1, 1] < min_cell_conf:
                continue
            if best is None or f.n_detected > best.n_detected:
                best = f
        frames.append((fr, best))

    runs: list[list[tuple]] = []
    cur: list[tuple] = []
    for fr, f in frames:
        if f is None:
            if cur:
                runs.append(cur)
            cur = []
            continue
        if cur:
            ref = cur[0][1]
            k, miss = _match_rotation(ref, f.colors)
            if f.colors[4] == ref[4] and miss <= max_mismatch:
                cur.append((fr, rotate_reading(f.colors, k),
                            np.rot90(f.confidence, -k).ravel()))
                continue
            runs.append(cur)
        cur = [(fr, f.colors, f.confidence.ravel())]
    if cur:
        runs.append(cur)

    keyframes = []
    for run in runs:
        if len(run) < min_frames:
            continue
        colors, known = [], []
        for i in range(9):
            votes = Counter(c[i] for _, c, conf in run if conf[i] >= min_cell_conf)
            if votes:
                letter, n = votes.most_common(1)[0]
                colors.append(letter)
                known.append(n / len(run) >= min_vote)
            else:
                colors.append("?")
                known.append(False)
        known[4] = True
        keyframes.append(Keyframe(
            face_color=colors[4], colors="".join(colors), known=known,
            start_frame=run[0][0].frame, end_frame=run[-1][0].frame,
            t0=run[0][0].t, t1=run[-1][0].t, n_frames=len(run)))
    return merge_repeats(keyframes)


def merge_repeats(keyframes: list[Keyframe]) -> list[Keyframe]:
    """Merge neighbouring keyframes that show the same face with the same colors."""
    out: list[Keyframe] = []
    for kf in keyframes:
        if out and out[-1].face_color == kf.face_color:
            prev = out[-1]
            k, miss = _match_rotation(prev.colors, kf.colors)
            rot = rotate_reading(kf.colors, k)
            rot_known = list(np.array(kf.known).reshape(3, 3)[::1].ravel())
            rot_known = list(np.rot90(np.array(kf.known).reshape(3, 3), -k).ravel())
            agree = all(a == b for a, b, x, y in zip(prev.colors, rot, prev.known, rot_known) if x and y)
            if agree:
                prev.known = [x or y for x, y in zip(prev.known, rot_known)]
                prev.colors = "".join(a if x else b for a, b, x in zip(prev.colors, rot, prev.known))
                prev.end_frame, prev.t1 = kf.end_frame, kf.t1
                prev.n_frames += kf.n_frames
                continue
        out.append(kf)
    return out
