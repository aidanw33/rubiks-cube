"""Could a pair of hands have made this move list?

Checks a solve file for the things that gave earlier reconstructions away:
turns squeezed into no time, turns that overlap, moves nobody saw, and states
that don't follow from one another.
"""

from __future__ import annotations

from .cube import Cube, is_rotation, parse_move
from .solvefile import SolveFile

FASTEST_TURN = 0.03  # seconds; even a flick takes a frame or two
MAX_RATE = 16.0  # turns per second over any RATE_WINDOW turns; practised algorithms reach 12-15
RATE_WINDOW = 5
_AXIS = {"U": "y", "D": "y", "R": "x", "L": "x", "F": "z", "B": "z", "M": "x", "E": "y", "S": "z"}


def check_continuity(sf: SolveFile) -> list[str]:
    """Problems found, in plain words (empty: every move leads to the next)."""
    out = []
    if sf.start_state and sf.end_state:
        if Cube(sf.start_state).apply(sf.alg).state != sf.end_state:
            out.append("the moves do not lead from the start state to the end state")
    timed = [(i, m) for i, m in enumerate(sf.moves) if m.t is not None]
    for (i, a), (j, b) in zip(timed, timed[1:]):
        name = f"move {j + 1} ({b.move} at {b.t:.2f}s)"
        if b.t < a.t - 1e-6:
            out.append(f"{name} comes before the move in front of it")
            continue
        end = a.t + (a.duration or 0)
        same_axis = _AXIS.get(parse_move(a.move)[0]) == _AXIS.get(parse_move(b.move)[0], "-")
        # Turning the whole cube while a layer still moves is possible.
        held = is_rotation(a.move) or is_rotation(b.move)
        if not held and not same_axis and b.t < end - 0.05:
            out.append(f"{name} starts before {a.move} has finished")
    face = [m for _, m in timed if not is_rotation(m.move)]
    for m in face:
        if m.duration is not None and m.duration < FASTEST_TURN:
            out.append(f"{m.move} at {m.t:.2f}s takes only {m.duration:.3f}s")
        if m.confidence == 0:
            out.append(f"{m.move} at {m.t:.2f}s was not seen in the video")
    i = 0
    while i + RATE_WINDOW < len(face):
        span = face[i + RATE_WINDOW].t - face[i].t
        if span < RATE_WINDOW / MAX_RATE:
            out.append(f"{RATE_WINDOW} turns in {span:.2f}s from {face[i].t:.2f}s: too fast for hands")
            i += RATE_WINDOW
        else:
            i += 1
    return out
