"""Reconstruct the starting state from the inspection part of a video.

Before the first turn the cube is only rotated in the hands, so every face
reading in that stretch shows the same state. For each face (named by its
center color) we take the reading most frames agree on, up to in-plane
rotation, then choose each face's rotation so that the faces seen side by
side touch along the right edges and the whole state is a solvable cube.
"""

from __future__ import annotations

from collections import defaultdict
from itertools import product

from .cube import FACES, SOLVED_COLORS, is_solvable
from .keyframes import rotate_reading
from .track import _scheme_faces, neighbour_across, rotated_slots


def _canonical(colors: str) -> tuple[str, int]:
    """(representative, k) with representative = rotate_reading(colors, k)."""
    options = [(rotate_reading(colors, k), k) for k in range(4)]
    return min(options)


def consensus_faces(segments, t_end: float):
    """Per center color: (reading, support, adjacency constraints in its frame)."""
    support = defaultdict(lambda: defaultdict(float))
    known_cells = defaultdict(dict)
    for seg in segments:
        if seg.t0 > t_end:
            break
        for color, fo in seg.faces.items():
            if not all(fo.known):
                continue
            rep, _ = _canonical(fo.colors)
            support[color][rep] += fo.n
            known_cells[color][rep] = True
    chosen = {}
    for color, reps in support.items():
        rep = max(reps, key=reps.get)
        chosen[color] = (rep, reps[rep])
    # Adjacency, re-expressed in the chosen reading's orientation.
    adj = defaultdict(list)
    for seg in segments:
        if seg.t0 > t_end:
            break
        for ca, side, cb in seg.adjacent:
            if ca not in chosen or ca not in seg.faces:
                continue
            colors = seg.faces[ca].colors
            rep, k = _canonical(colors) if "?" not in colors else (None, 0)
            if rep != chosen[ca][0]:
                continue
            # colors rotated by k is rep, so a side s of colors is side s+k of rep.
            adj[ca].append(((side + k) % 4, cb))
    return chosen, adj


def reconstruct_start(segments, t_end: float, scheme: dict[str, str] | None = None):
    """Return (state, score) for the most consistent solvable starting state,
    or (None, 0) when the inspection views don't pin one down."""
    scheme = scheme or SOLVED_COLORS
    face_of = _scheme_faces(scheme)
    chosen, adj = consensus_faces(segments, t_end)
    if set(chosen) != set(face_of):
        return None, 0
    colors = list(face_of)
    # Rotations allowed by adjacency (votes), best first.
    rot_scores = {}
    for c in colors:
        scores = []
        for r in range(4):
            agree = sum(neighbour_across(face_of[c], r, side) == face_of[cb] for side, cb in adj[c])
            scores.append(agree)
        rot_scores[c] = scores
    placed = {c: [(rotated_slots(face_of[c], r), chosen[c][0]) for r in range(4)] for c in colors}
    options = sorted(((sum(rot_scores[c][r] for c, r in zip(colors, rots)), rots)
                      for rots in product(range(4), repeat=len(colors))), key=lambda o: -o[0])
    for score, rots in options:
        state = ["?"] * 54
        for c, r in zip(colors, rots):
            slots, reading = placed[c][r]
            for slot, color in zip(slots, reading):
                state[slot] = color
        s = "".join(state)
        if is_solvable(s):
            return s, score
    return None, -1


__all__ = ["reconstruct_start", "consensus_faces", "FACES"]
