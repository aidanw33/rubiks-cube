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
from .fit import AXES, COLORS, IN_LAYER, MIDDLES, fit_many, rotvec, score_many, shrink
from .lookback import _PRICES, _NAMES, effect, other_turns, shares
from .video import Video

QUARTER = np.pi / 2
START_TURN = 4.0  # evidence a turn must earn before it is believed
MIDDLE = 3.0  # more than that for a turn of a middle layer, which is rarer
HIDDEN = 13.0  # a whole turn nobody saw
SHOWS = 2.0  # evidence its result must add: until then there is no telling, and no need to guess
STIRS = 1.0  # and what a turn must add in the frame it begins
SPUN = {1: 8.0, 2: 40.0}  # more if it was the cube that went around, by quarter turns, within one frame
JUMP = 6.0  # a layer moving more than JUMP_ANGLE between two frames
JUMP_ANGLE = 1.0
MOVING = 0.12  # a layer turned further than this is mid-turn
STARTS_WITHIN = 20.0  # only cubes this close to the best one start turns
UPSET = 0.85  # evidence below this share of the last frame's: something moved fast
UPSET_MOST = 12  # explanations given extra tries then
REFIT_SLACK = 25.0
REFIT_MOST = 160
SNAP = 3.0  # a layer going from mid-turn to aligned between two frames
PER_STATE = 4  # explanations kept with the same cube, so others get a place too
STARTS_MOST = 120  # turns begun that are fitted with full care, after a quick look at them all
LEADERS = 25  # explanations fitted with full care
LEARN_EVERY = 300  # frames between updates of the color model
LEARN_FIRST = (60, 100, 150, 220)  # sooner at the start, when it knows least
LEARN_STEP = 6  # one frame in this many is learned from
SAME_HOLD = 1 + 2 * np.cos(0.6)  # trace of the rotation between two poses 0.6 rad apart
SOLVED_FOR = 45  # frames of a solved cube after which the solve is over
LOST = 10.0  # evidence below this for LOST_FOR frames: the cube is not where it is thought to be
LOST_FOR = 4
FIND_WITHIN = 45  # frames after such a stretch in which the cube may be picked up again
FOUND = 12.0  # evidence it takes to believe it was picked up again unturned
LOOK_BACK = 15  # frames between looks back for turns that explain the past better
LOOK_BACK_OVER = 150  # frames looked back over
SETTLE = 0.35  # a layer this close to aligned may count as at rest
_PERM = {(k, s): move_permutation(FACES[k] + ("" if s > 0 else "'")) for k in range(6) for s in (1, -1)}
# Every completed turn: its quarter turns, its facelet permutation, and the
# rotation of the cube that goes with it when the layer is what is held.
_HIDDEN = [(((k, s),) * n, move_permutation(FACES[k] + m), _rotation_matrix(_NORMAL[FACES[k]], s * n))
           for k in range(6) for s, n, m in ((1, 1, ""), (-1, 1, "'"), (1, 2, "2"))]
# The quarter turns of outer layers that make up a quarter turn of each layer in fit.IN_LAYER.
_OPPOSITE = {FACES.index(a): FACES.index(b) for a, b in ("UD", "DU", "LR", "RL", "FB", "BF")}
_QUARTERS = {(k, s): ((k, s),) for k in range(6) for s in (1, -1)}
_QUARTERS |= {(6 + i, s): ((FACES.index(f), s), (_OPPOSITE[FACES.index(f)], -s))
              for i, f in enumerate(MIDDLES) for s in (1, -1)}


def turning(layer: int, k: int) -> bool:
    """Is outer layer k (one of) what turns when ``layer`` does?"""
    return layer >= 0 and any(k == q for q, _ in _QUARTERS[layer, 1])


def _turned(state, quarters):
    for q in quarters:
        state = state[_PERM[q]]
    return state


@dataclass
class Hyp:
    state: np.ndarray
    R: np.ndarray
    t: np.ndarray
    layer: int = -1  # row of fit.IN_LAYER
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
        state, theta, q = _turned(state, _QUARTERS[layer, 1]), theta - QUARTER, q + _QUARTERS[layer, 1]
    while theta <= -QUARTER / 2:
        state, theta, q = _turned(state, _QUARTERS[layer, -1]), theta + QUARTER, q + _QUARTERS[layer, -1]
    return state, theta, q


def _orthonormal(R):
    u, _, vt = np.linalg.svd(R)
    return u @ vt


def _small_power(R, p):
    """R to the power p for a small rotation."""
    import cv2

    return cv2.Rodrigues(cv2.Rodrigues(R)[0] * p)[0]


def _rotation_matrix_by(axis, angle):
    out = np.eye(3)
    rotvec(*(angle * np.asarray(axis, float)), out)
    return out


@dataclass
class _Try:
    """One explanation of the next frame, to be fitted to it."""

    parent: Hyp
    R: np.ndarray
    t: np.ndarray
    layer: int = -1
    theta: float = 0.0
    spread: float = 0.0  # how far theta may move
    extra: float = 0.0  # cost on top of the evidence
    held: int = 0  # 1: the layer stays put and the rest of the cube turns
    done: tuple = ()  # quarter turns finished on the way to this frame

    @property
    def state(self) -> np.ndarray:
        return _turned(self.parent.state, self.done)


def step(hyps: list[Hyp], L, frame: int, f: float, ref_area: float, beam: int = 90,
         prune: float = 45.0) -> list[Hyp]:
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
    jobs: list[_Try] = []
    for i, h in enumerate(hyps):
        R0, t0 = guesses[2 * i + int(e[2 * i + 1] > e[2 * i])]
        if h.layer < 0 or abs(h.theta) < SETTLE:
            jobs.append(_Try(h, R0, t0))
        elif h.layer >= 0:
            # A fast layer can snap home within one frame, either way.
            way = 1 if h.theta > 0 else -1
            jobs.append(_Try(h, R0, t0, extra=SNAP))
            jobs.append(_Try(h, R0, t0, extra=SNAP, done=_QUARTERS[h.layer, way]))
        if h.layer >= 0:
            jobs += [_Try(h, R0, t0, h.layer, h.theta, 0.35, held=held) for held in (0, 1)]

    def run(tries: list[_Try], n: int, iters: int) -> list[Hyp]:
        v, e, Rn, tn, th = fit_many(
            L, [j.state for j in tries], [j.R for j in tries], [j.t for j in tries],
            [j.layer for j in tries], [j.theta for j in tries], [j.spread for j in tries],
            [j.held for j in tries], f, ref_area, n=n, iters=iters, seed=frame * 1000)
        out = []
        for i, j in enumerate(tries):
            h, state, theta, q, jump = j.parent, j.state, 0.0, j.done, 0.0
            if j.layer >= 0:
                state, theta, q = _canonical(h.state, j.layer, th[i])
                if abs(th[i] - (h.theta if h.layer == j.layer else 0.0)) > JUMP_ANGLE:
                    jump = JUMP
            out.append(Hyp(state, Rn[i], tn[i], j.layer, theta, h.cost - v[i] + j.extra + jump, e[i],
                           None, None, frame, h, q))
        return out

    # The leaders get a careful fit; the many long shots a quick one.
    guess = {id(h): guesses[2 * i: 2 * i + 2] for i, h in enumerate(hyps)}
    lead = {id(h) for h in hyps[:LEADERS]}
    allc = run([j for j in jobs if id(j.parent) in lead], 96, 8)
    rest = [j for j in jobs if id(j.parent) not in lead]
    if rest:
        allc += run(rest, 40, 5)
    # From the best aligned fit of each parent, a layer may start turning, or
    # may have finished a turn the camera could not see (under a hand, or on
    # the far side), which costs more.
    base: dict[tuple, Hyp] = {}
    for c in allc:
        key = (id(c.parent), c.quarters)
        if c.layer < 0 and (key not in base or c.cost < base[key].cost):
            base[key] = c
    best = min(c.cost for c in allc)
    base_list = [c for c in base.values() if c.cost < best + prune]
    # Where the picture suddenly fits worse, something turned fast, and the
    # pose just fitted to the unturned cube is off: also try the expected one.
    upset = [c for c in base_list if c.evidence < UPSET * c.parent.evidence]
    poses = [(c, c.R, c.t) for c in base_list] + [(c, *guess[id(c.parent)][1]) for c in upset[:UPSET_MOST]]
    starts = [_Try(c.parent, R, t, k, 0.0, 1.2, START_TURN + MIDDLE * (k >= 6), held) for c, R, t in poses
              if not c.quarters and c.cost < best + STARTS_WITHIN
              for k in range(len(IN_LAYER)) if c.parent.layer != k for held in (0, 1)]
    if len(starts) > STARTS_MOST:
        starts = _promising(starts, L, f, ref_area)
    if starts:
        still = {id(c.parent): c.cost for c in base_list if not c.quarters}
        allc += [s for s in run(starts, 128, 8)
                 if s.cost - START_TURN - MIDDLE * (s.layer >= 6) < still[id(s.parent)] - STIRS]
    if base_list:
        # ... either with the cube staying where it is or with the layer held
        # and the rest of the cube turned.
        shaken = {id(c) for c in upset}
        cand = [(c, q, c.state[perm], R if not held else R @ T, t, HIDDEN + (SPUN[len(q)] if held else 0.0))
                for c in base_list
                for R, t in [(c.R, c.t)] + (guess[id(c.parent)] if id(c) in shaken else [])
                for q, perm, T in _HIDDEN for held in (0, 1)]
        e = score_many(L, [k[2] for k in cand], [k[3] for k in cand], [k[4] for k in cand],
                       [-1] * len(cand), [0.0] * len(cand), f, ref_area)
        again = []
        for (c, q, st, R, t, price), ev in zip(cand, e):
            cost = c.cost + c.evidence - ev + price
            if cost < best + prune and ev > c.evidence + SHOWS:
                allc.append(Hyp(st, R, t, -1, 0.0, cost, ev, None, None, frame, c.parent, c.quarters + q, True))
            if id(c) in shaken and cost < best + prune + REFIT_SLACK:
                again.append((cost, len(again), c, q, st, R, t, price))
        # A turn nobody saw usually comes with a pose nobody predicted.
        again = sorted(again, key=lambda k: k[:2])[:REFIT_MOST]
        if again:
            n = len(again)
            v, ev, Rn, tn, _ = fit_many(L, [k[4] for k in again], [k[5] for k in again], [k[6] for k in again],
                                        [-1] * n, [0.0] * n, [0.0] * n, [0] * n, f, ref_area, n=64, iters=6,
                                        seed=frame * 1000 + 500)
            for j, (_, _, c, q, st, _, _, price) in enumerate(again):
                cost = c.parent.cost - v[j] + price + (SNAP if c.quarters else 0.0)
                if cost - price > c.cost - SHOWS:
                    continue
                allc.append(Hyp(st, Rn[j], tn[j], -1, 0.0, cost, ev[j], None, None, frame, c.parent,
                                c.quarters + q, True))
    # One entry per state, turn in progress and way of holding the cube.
    out, seen, count = [], {}, {}
    best = min(c.cost for c in allc)
    for c in sorted(allc, key=lambda c: c.cost):
        if c.cost > best + prune or len(out) >= beam:
            break
        key = (c.state.tobytes(), (c.layer, c.theta > 0) if abs(c.theta) > MOVING else None)
        same = c.state.tobytes()
        if count.get(same, 0) >= PER_STATE:
            continue
        held = seen.setdefault(key, [])
        if any(np.vdot(c.R, R) > SAME_HOLD for R in held):
            continue
        held.append(c.R)
        count[same] = count.get(same, 0) + 1
        c.price = c.cost - c.parent.cost + c.evidence
        if c.parent is not None and abs(c.parent.frame - frame) == 1:
            c.vR = c.R @ c.parent.R.T
            c.vt = c.t - c.parent.t
        out.append(c)
    return out


_LOOKS = np.array([-1.0, -0.6, -0.25, 0.25, 0.6, 1.0])  # angles of a turn just begun
_TURNS = np.array([[_rotation_matrix_by(AXES[k], a) for a in _LOOKS] for k in range(len(AXES))])


def _promising(starts: list[_Try], L, f: float, ref_area: float) -> list[_Try]:
    """The starts of turns that look best at a few angles, before any fitting."""
    m = len(_LOOKS)
    states = np.repeat([j.state for j in starts], m, axis=0)
    layers = np.repeat([j.layer for j in starts], m)
    R = np.stack([j.R @ T if j.held else j.R for j in starts for T in _TURNS[j.layer]])
    t = np.repeat([j.t for j in starts], m, axis=0)
    e = score_many(L, states, R, t, layers, np.tile(_LOOKS, len(starts)), f, ref_area).reshape(-1, m).max(axis=1)
    cost = np.array([j.parent.cost + j.extra for j in starts]) - e
    return [starts[i] for i in np.argsort(cost, kind="stable")[:STARTS_MOST]]


def follow(video: Video, setup, state, first: int, last: int | None = None, progress=None, beam: int = 90,
           start: Hyp | None = None, goal: Hyp | None = None, learn: bool = True, prune: float = 45.0) -> list[Hyp]:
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
    lost = _Lost()
    past = _Past(setup.f, setup.ref_area)
    for count, (frame, small) in enumerate(images, 1):
        if frame in setup.poses:
            hyps = hyps + lost.found(hyps, setup.poses[frame], frame - way, way)
        hyps = step(hyps, pixels.evidence(small), frame, setup.f, setup.ref_area, beam=beam, prune=prune)
        lost.saw(hyps)
        past.saw(frame, small)
        if count % LOOK_BACK == 0:
            hyps = past.reconsider(hyps, pixels)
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


class _Past:
    """The last few seconds, for finding turns the tracker missed or got wrong
    once later frames tell (see :mod:`rubiks.lookback`)."""

    def __init__(self, f: float, ref_area: float):
        self.f, self.ref_area = f, ref_area
        self.images: dict[int, np.ndarray] = {}
        self.shares: dict[int, tuple[Hyp, np.ndarray]] = {}  # by frame, for the best explanation

    def saw(self, frame: int, small: np.ndarray) -> None:
        self.images[frame] = small
        while len(self.images) > LOOK_BACK_OVER:
            old = next(iter(self.images))
            del self.images[old]
            self.shares.pop(old, None)

    def reconsider(self, hyps: list[Hyp], pixels) -> list[Hyp]:
        """``hyps``, with any explanation added that beats the best of them."""
        track = [h for h in path(hyps[0]) if h.frame in self.images]
        if len(track) < 2:
            return hyps
        for h in track:
            if self.shares.get(h.frame, (None,))[0] is not h:
                self.shares[h.frame] = h, shares(pixels.evidence(self.images[h.frame]), h, self.f, self.ref_area)
        evidence = [self.shares[h.frame][1] for h in track]
        own = sum(h.price - e[np.arange(54), h.state].sum() for h, e in zip(track[1:], evidence[1:]))
        better = [_with_turns(track, evidence, turns) for cost, turns in other_turns(track, evidence)
                  if turns and cost < own]
        return sorted(hyps + better, key=lambda h: h.cost)


def _with_turns(track: list[Hyp], evidence: list[np.ndarray], turns: list[tuple[int, str]]) -> Hyp:
    """The end of ``track`` once ``turns`` (from lookback.other_turns) are put in."""
    put = dict(turns)
    prices = {name: price for (name, _), price in zip(_NAMES, _PRICES)}
    first = min(put)
    h, seen = track[first - 1], np.asarray(track[first - 1].state)  # seen: colors by place in the picture
    T = np.eye(3)  # from the track's idea of where the centers are to the right one
    for i in range(first, len(track)):
        old = track[i]
        for q in old.quarters:
            seen = seen[_PERM[q]]
        quarters, price = _seen_from(T, old.quarters), old.price
        if i in put:
            seen = seen[move_permutation(put[i])]
            more, centers = effect(put[i])
            quarters += _seen_from(T, more)
            T = T @ centers.T
            price += prices[put[i]]
        layer, theta = old.layer, old.theta
        if layer >= 0:
            layer, way = _layer_along(T @ AXES[layer], layer >= len(FACES))
            theta *= way
        e = float(evidence[i][np.arange(54), seen].sum())
        h = Hyp(_turned(h.state, quarters), old.R @ T.T, old.t, layer, theta, h.cost + price - e, e,
                old.vR, old.vt, old.frame, h, quarters, i in put or old.hidden, price)
    return h


def _layer_along(axis: np.ndarray, middle: bool) -> tuple[int, int]:
    """(row of fit.IN_LAYER, +1 or -1 if it turns the other way around)"""
    along = AXES @ axis
    if not middle:
        return int(np.argmax(along[:len(FACES)])), 1
    k = len(FACES) + int(np.argmax(np.abs(along[len(FACES):])))
    return k, 1 if along[k] > 0 else -1


def _seen_from(T: np.ndarray, quarters: tuple) -> tuple:
    return tuple((_layer_along(T @ AXES[k], False)[0], s) for k, s in quarters)


class _Lost:
    """Remembers the cube from before it went out of sight or jumped (a cut in
    the video), so that it can be picked up again where a face reading shows
    it, as it was."""

    def __init__(self):
        self.good: list[Hyp] = []
        self.bad = 0  # frames in a row without a fit
        self.since = FIND_WITHIN + 1  # frames since such a stretch

    def saw(self, hyps: list[Hyp]) -> None:
        self.bad = self.bad + 1 if hyps[0].evidence < LOST else 0
        self.since = 0 if self.bad >= LOST_FOR else self.since + 1
        if self.bad == 0 and self.since > FIND_WITHIN:
            self.good = [h for h in hyps[:20] if abs(h.theta) < SETTLE]

    def found(self, hyps: list[Hyp], pose, frame: int, way: int) -> list[Hyp]:
        """Explanations up to ``frame`` in which nothing turned meanwhile."""
        if self.since > FIND_WITHIN:
            return []
        out, seen = [], set()
        for h in self.good:
            if h.state.tobytes() in seen or len(out) == 3 or h.frame == frame:
                continue
            seen.add(h.state.tobytes())
            cost = min(h.cost, hyps[0].cost) + FOUND + h.cost - self.good[0].cost
            for f in range(h.frame + way, frame + way, way):
                R, t = pose if f == frame else (h.R, h.t)
                h = Hyp(h.state, R, t, frame=f, parent=h, cost=cost)
            out.append(h)
        return out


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
