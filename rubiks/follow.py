"""Follow the cube through a video, frame by frame.

Each hypothesis is a complete description of the cube in the current frame:
which state it is in, how it is held (rotation and position), and which layer
is part-way through a turn and by how much. The next frame is explained by
moving the cube a little, turning the layer a little further, or starting a
turn, and :mod:`rubiks.fit` says how well each explanation matches the
picture. Because one frame can only change one layer by a plausible angle,
every state in the result leads to the next by a turn that was seen happening.

States are kept in a frame fixed to the centres (white U, green F), so the
pose says how the solver holds the cube; :mod:`rubiks.handheld` turns that
into x/y/z rotations.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cube import FACES, _NORMAL, _rotation_matrix, move_permutation
from .fit import COLORS, fit_many, score_many, shrink
from .video import Video

QUARTER = np.pi / 2
START_TURN = 4.0  # evidence a turn must earn before it is believed
HIDDEN = 13.0  # a whole turn nobody saw
JUMP = 6.0  # a layer moving more than JUMP_ANGLE between two frames
JUMP_ANGLE = 1.0
MOVING = 0.12  # a layer turned further than this is mid-turn
STARTS_WITHIN = 20.0  # only cubes this close to the best one start turns
LEADERS = 25  # explanations fitted with full care
LEARN_EVERY = 300  # frames between updates of the color model
LEARN_FIRST = (60, 100, 150, 220)  # sooner at the start, when it knows least
LEARN_STEP = 6  # one frame in this many is learned from
SAME_HOLD = 1 + 2 * np.cos(0.6)  # trace of the rotation between two poses 0.6 rad apart
SOLVED_FOR = 45  # frames of a solved cube after which the solve is over
SETTLE = 0.35  # a layer this close to aligned may count as at rest
_PERM = {(k, s): move_permutation(FACES[k] + ("" if s > 0 else "'")) for k in range(6) for s in (1, -1)}
# Every completed turn: its quarter turns, its facelet permutation, and the
# rotation of the cube that goes with it when the layer is what is held.
_HIDDEN = [(((k, s),) * n, move_permutation(FACES[k] + m), _rotation_matrix(_NORMAL[FACES[k]], s * n))
           for k in range(6) for s, n, m in ((1, 1, ""), (-1, 1, "'"), (1, 2, "2"))]


@dataclass
class Hyp:
    state: np.ndarray
    R: np.ndarray
    t: np.ndarray
    layer: int = -1
    theta: float = 0.0  # clockwise, in (-45, 45] degrees from the state
    cost: float = 0.0
    evidence: float = 0.0
    vR: np.ndarray | None = None  # rotation since the previous frame
    vt: np.ndarray | None = None
    frame: int = -1
    parent: "Hyp | None" = None
    quarters: tuple = ()  # (layer, +1 or -1) quarter turns passed on this step
    hidden: bool = False  # those turns were out of sight and known only by their result
    price: float = 0.0  # cost of this step beyond the evidence: turns begun, jumps


def _canonical(state, layer, theta):
    q = ()
    while theta > QUARTER / 2:
        state, theta, q = state[_PERM[layer, 1]], theta - QUARTER, q + ((layer, 1),)
    while theta <= -QUARTER / 2:
        state, theta, q = state[_PERM[layer, -1]], theta + QUARTER, q + ((layer, -1),)
    return state, theta, q


def _orthonormal(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


def _small_power(R, p):
    """R to the power p for a small rotation."""
    import cv2

    return cv2.Rodrigues(cv2.Rodrigues(R)[0] * p)[0]


def step(hyps: list[Hyp], L, frame: int, f: float, ref_area: float, beam: int = 90,
         prune: float = 45.0, reacquire=()) -> list[Hyp]:
    """All hypotheses for the next frame, best first."""
    # Where each cube is expected: carrying on moving, or staying put.
    guesses = []
    for h in hyps:
        guesses.append((h.R, h.t))
        guesses.append((h.R, h.t) if h.vR is None else
                       (_orthonormal(_small_power(h.vR, 0.8) @ h.R), h.t + 0.8 * h.vt))
    twice = [h for h in hyps for _ in (0, 1)]
    e = score_many(L, [h.state for h in twice], [g[0] for g in guesses], [g[1] for g in guesses],
                   [h.layer for h in twice], [h.theta for h in twice], f, ref_area)
    jobs = []  # (parent, R0, t0, layer, theta0, spread, extra cost, layer held)
    for i, h in enumerate(hyps):
        R0, t0 = guesses[2 * i + int(e[2 * i + 1] > e[2 * i])]
        if h.layer < 0 or abs(h.theta) < SETTLE:
            jobs.append((h, R0, t0, -1, 0.0, 0.0, 0.0, 0))
        if h.layer >= 0:
            jobs += [(h, R0, t0, h.layer, h.theta, 0.35, 0.0, held) for held in (0, 1)]
    # Lost cube: also try poses read directly from the frame.
    for R0, t0 in reacquire:
        for h in hyps[:3]:
            jobs.append((h, R0, t0, -1, 0.0, 0.0, 8.0, 0))

    def run(jobs, n, iters):
        v, e, Rn, tn, th = fit_many(
            L, [j[0].state for j in jobs], [j[1] for j in jobs], [j[2] for j in jobs],
            [j[3] for j in jobs], [j[4] for j in jobs], [j[5] for j in jobs],
            [j[7] for j in jobs], f, ref_area, n=n, iters=iters, seed=frame * 1000)
        out = []
        for i, (h, _, _, layer, _, _, extra, _) in enumerate(jobs):
            state, theta, q = (h.state, 0.0, ()) if layer < 0 else _canonical(h.state, layer, th[i])
            jump = JUMP if layer >= 0 and abs(th[i] - (h.theta if h.layer == layer else 0.0)) > JUMP_ANGLE else 0.0
            c = h.cost - v[i] + extra + jump
            out.append(Hyp(state, Rn[i], tn[i], layer, theta, c, e[i], None, None, frame, h, q))
        return out

    # The leaders get a careful fit; the many long shots a quick one.
    lead = {id(h) for h in hyps[:LEADERS]}
    allc = run([j for j in jobs if id(j[0]) in lead], 96, 8)
    rest = [j for j in jobs if id(j[0]) not in lead]
    if rest:
        allc += run(rest, 40, 5)
    # From the best aligned fit of each parent, a layer may start turning, or
    # may have finished a turn the camera could not see (under a hand, or on
    # the far side), which costs more.
    base: dict[int, Hyp] = {}
    for c in allc:
        if c.layer < 0 and (id(c.parent) not in base or c.cost < base[id(c.parent)].cost):
            base[id(c.parent)] = c
    best = min(c.cost for c in allc)
    base_list = [c for c in base.values() if c.cost < best + prune]
    starts = [(c.parent, c.R, c.t, k, 0.0, 1.2, START_TURN, held) for c in base_list
              if c.cost < best + STARTS_WITHIN for k in range(6) if c.parent.layer != k for held in (0, 1)]
    if starts:
        allc += run(starts, 128, 8)
    if base_list:
        # ... either with the cube staying where it is or with the layer held
        # and the rest of the cube turned.
        cand = [(c, q, c.state[perm], c.R if not held else c.R @ T)
                for c in base_list for q, perm, T in _HIDDEN for held in (0, 1)]
        e = score_many(L, [k[2] for k in cand], [k[3] for k in cand], [k[0].t for k in cand],
                       [-1] * len(cand), [0.0] * len(cand), f, ref_area)
        for (c, q, st, R), ev in zip(cand, e):
            cost = c.cost + c.evidence - ev + HIDDEN
            if cost < best + prune:
                allc.append(Hyp(st, R, c.t, -1, 0.0, cost, ev, None, None, frame, c.parent, q, True))
    # One entry per state, turn in progress and way of holding the cube.
    out, seen = [], {}
    best = min(c.cost for c in allc)
    for c in sorted(allc, key=lambda c: c.cost):
        if c.cost > best + prune or len(out) >= beam:
            break
        key = (c.state.tobytes(), (c.layer, c.theta > 0) if abs(c.theta) > MOVING else None)
        held = seen.setdefault(key, [])
        if any(np.vdot(c.R, R) > SAME_HOLD for R in held):
            continue
        held.append(c.R)
        c.price = c.cost - c.parent.cost + c.evidence
        if c.parent is not None and abs(c.parent.frame - frame) == 1:
            c.vR = c.R @ c.parent.R.T
            c.vt = c.t - c.parent.t
        out.append(c)
    return out


def follow(video: Video, setup, state, first: int, last: int | None = None, progress=None, beam: int = 90,
           start: Hyp | None = None, goal: Hyp | None = None, learn: bool = True) -> list[Hyp]:
    """Track the cube from ``first`` (a frame with a pose in setup.poses) to
    ``last``, forward or, when ``last`` is the earlier one, backward in time.
    Returns one Hyp per frame in the video's order: the best explanation of
    the whole stretch, not the best guess of each frame on its own. Going
    forward it stops once the cube has been solved for a moment.

    ``start`` takes the pose from a track instead. With ``goal``, only
    explanations that arrive at that cube, held that way, count: the result
    is empty if there are none."""
    back = last is not None and last < first
    way = -1 if back else 1
    colors = np.array([COLORS.index(c) for c in state]) if isinstance(state, str) else state
    pose = (start.R, start.t) if start else setup.poses[first]
    hyps = [Hyp(colors, *pose, frame=first - way)]
    pixels = setup.colors.model()
    recent: dict[int, np.ndarray] = {}  # frames to learn colors from
    if back:
        images = video.read_back(first, last, shrink)
    else:
        images = ((i, shrink(im)) for i, im in video.read(range(first, video.n if last is None else last + 1)))
    solved_for = 0
    for count, (frame, small) in enumerate(images, 1):
        hyps = step(hyps, pixels.evidence(small), frame, setup.f, setup.ref_area, beam=beam)
        if learn and count % LEARN_STEP == 0:
            recent[frame] = small
        if learn and (count % LEARN_EVERY == 0 or count in LEARN_FIRST):
            _learn(setup, pixels, hyps[0], recent, lambda f: (frame - f) * way >= 30)
            pixels = setup.colors.model()
            if progress and count % LEARN_EVERY == 0:
                progress(f"followed {'back ' if back else ''}to {frame / video.fps:.0f}s, "
                         f"match {hyps[0].evidence:.0f}")
        solved_for = solved_for + 1 if _is_solved(hyps[0].state) and abs(hyps[0].theta) < SETTLE else 0
        if not back and goal is None and solved_for >= SOLVED_FOR and not _is_solved(colors):
            break
    if goal is not None:
        hyps = [h for h in hyps if (h.state == goal.state).all() and np.vdot(h.R, goal.R) > SAME_HOLD
                and abs(h.theta) < SETTLE]
        if not hyps:
            return []
    track = path(hyps[0])[1:]
    return in_reverse(track) if back else track


def _is_solved(state: np.ndarray) -> bool:
    faces = state.reshape(6, 9)
    return bool((faces == faces[:, :1]).all())


def in_reverse(track: list[Hyp]) -> list[Hyp]:
    """A track made backward in time, as if it had been made forward: every
    turn is undone, and belongs to the frame after it instead of before."""
    out = []
    for i in range(len(track) - 1, -1, -1):
        # Going from the video's frame before to this one undoes what the
        # backward track did between them.
        later = track[i + 1] if i + 1 < len(track) else None
        q = tuple((k, -s) for k, s in reversed(later.quarters)) if later else ()
        h = track[i]
        out.append(Hyp(h.state, h.R, h.t, h.layer, h.theta, h.cost, h.evidence, frame=h.frame,
                       quarters=q, hidden=bool(later and later.hidden), price=h.price))
    return out


def _learn(setup, pixels, best: Hyp, recent: dict, ready) -> None:
    """Add the frames that are ``ready`` to the color model, where the track
    is beyond doubt: the picture backs it as well as in the best stretches."""
    track = path(best)[1:]
    good = 0.75 * np.percentile([h.evidence for h in track], 80)
    at = {h.frame: h for h in track}
    for f in [f for f in recent if ready(f)]:
        small, h = recent.pop(f), at.get(f)
        if h is not None and h.evidence > good:
            setup.colors.add(small, pixels.table, h.state, h.R, h.t, h.layer, h.theta, setup.f)


def path(h: Hyp) -> list[Hyp]:
    out = []
    while h is not None:
        out.append(h)
        h = h.parent
    return out[::-1]
