"""Infer a move list from keyframes by constraint search.

The cube state is tracked in a frame fixed to the centers (white on U,
green on F with the standard color scheme), so regrips and whole-cube
rotations change nothing and only face turns matter. The starting state is
unknown: a hypothesis is a move sequence, and every keyframe it must pass
through pins some facelets of the *start* state (pulled back through the
moves so far). A hypothesis survives while those pins agree with each other
and still describe a real cube (every corner and edge a distinct, existing
piece).

Search runs keyframe by keyframe. For each hypothesis it tries 0, 1, 2...
extra turns before the next keyframe, plus the four in-plane rotations of
the keyframe reading, and keeps the shortest consistent hypotheses (a beam).
Several hypotheses usually survive: they are equally good explanations of
what the camera saw, which is how unsure moves are reported.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from itertools import product

import numpy as np

from .cube import FACES, Cube, move_permutation, parse_move
from .infer import FACE_TURNS
from .keyframes import Keyframe

# One ignored sticker reading costs as much as this many extra turns.
MISREAD_COST = 1.5
COLOR_TO_INT = {c: i for i, c in enumerate("WYGBRO")}
INT_TO_COLOR = "WYGBRO"


def _scheme_faces(scheme: dict[str, str]) -> dict[str, str]:
    """Map center color -> face letter."""
    return {v: k for k, v in scheme.items()}


def _face_slots(face: str) -> np.ndarray:
    return np.arange(9).reshape(3, 3) + FACES.index(face) * 9


def rotated_slots(face: str, k: int) -> np.ndarray:
    """Slot index of each image cell when the reading is the face rotated k
    quarter turns clockwise on screen."""
    return np.rot90(_face_slots(face), -k).ravel()


# ---- piece validity ------------------------------------------------------

def _piece_slots() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    groups: dict[tuple, list[int]] = {}
    from .cube import POSITIONS

    for i, p in enumerate(POSITIONS):
        groups.setdefault(tuple(p), []).append(i)
    corners = [tuple(g) for g in groups.values() if len(g) == 3]
    edges = [tuple(g) for g in groups.values() if len(g) == 2]
    return corners, edges


CORNER_SLOTS, EDGE_SLOTS = _piece_slots()


def _placements(scheme: dict[str, str]) -> dict[tuple[int, ...], set[tuple[int, ...]]]:
    """Every color tuple each piece slot can show on a legal cube."""
    seen: dict[tuple[int, ...], set[tuple[int, ...]]] = {s: set() for s in CORNER_SLOTS + EDGE_SLOTS}
    frontier = {Cube.solved(scheme).state}
    done: set[str] = set()
    moves = FACE_TURNS
    while frontier and any(len(v) < 24 for v in seen.values()):
        nxt = set()
        for st in frontier:
            for s in seen:
                seen[s].add(tuple(COLOR_TO_INT[st[i]] for i in s))
            done.add(st)
            for m in moves:
                n = Cube(st).move(m).state
                if n not in done:
                    nxt.add(n)
        frontier = nxt
    return seen


@dataclass
class _Checker:
    scheme: dict[str, str]
    placements: dict = field(init=False)

    def __post_init__(self):
        self.placements = _placements(self.scheme)

    def consistent(self, pins: np.ndarray) -> bool:
        """pins: (54,) start-state colors as ints, -1 unknown."""
        for slots_list in (CORNER_SLOTS, EDGE_SLOTS):
            options = []
            for s in slots_list:
                known = pins[list(s)]
                if (known < 0).all():
                    options.append(None)
                    continue
                pieces = {frozenset(t) for t in self.placements[s]
                          if all(k < 0 or k == c for k, c in zip(known, t))}
                if not pieces:
                    return False
                options.append(pieces)
            if not _has_matching([o for o in options if o is not None]):
                return False
        return True


def _has_matching(options: list[set]) -> bool:
    """Can each slot take a distinct piece from its option set?"""
    match: dict = {}

    def augment(i: int, seen: set) -> bool:
        for p in options[i]:
            if p in seen:
                continue
            seen.add(p)
            if p not in match or augment(match[p], seen):
                match[p] = i
                return True
        return False

    order = sorted(range(len(options)), key=lambda i: len(options[i]))
    return all(augment(i, set()) for i in order)


# ---- search ----------------------------------------------------------------

def _redundant(prev: str | None, nxt: str) -> bool:
    if prev is None:
        return False
    p, n = parse_move(prev)[0], parse_move(nxt)[0]
    if p == n:
        return True
    opposite = {"U": "D", "R": "L", "F": "B"}
    return opposite.get(n) == p  # keep only one order of commuting pairs


def _sequences(depth: int) -> list[tuple[str, ...]]:
    out = []
    for seq in product(FACE_TURNS, repeat=depth):
        if all(not _redundant(a, b) for a, b in zip(seq, seq[1:])):
            out.append(seq)
    return out


@dataclass
class Hypothesis:
    moves: list[tuple[str, int]]  # (move, keyframe index it happened before)
    perm: np.ndarray  # slot -> start facelet
    pins: np.ndarray  # start facelet colors, -1 unknown
    rotations: list[int]
    misreads: int = 0  # keyframe cells that had to be ignored

    @property
    def n_moves(self) -> int:
        return len(self.moves)

    @property
    def cost(self) -> float:
        return self.n_moves + MISREAD_COST * self.misreads


def search_moves(
    keyframes: list[Keyframe],
    scheme: dict[str, str] | None = None,
    max_gap_moves: int = 4,
    beam: int = 300,
    min_turn_time: float = 0.03,
    max_misreads: int = 1,
    progress: bool = False,
) -> list[Hypothesis]:
    """Return the best hypotheses (fewest moves first) for the keyframes."""
    from .cube import SOLVED_COLORS

    scheme = scheme or SOLVED_COLORS
    face_of = _scheme_faces(scheme)
    checker = _Checker(scheme)
    seqs = {d: _sequences(d) for d in range(max_gap_moves + 1)}
    seq_perm = {
        d: np.array([_compose(s) for s in seqs[d]]) if d else np.arange(54)[None]
        for d in seqs
    }

    pins0 = np.full(54, -1)
    for f, c in scheme.items():
        pins0[FACES.index(f) * 9 + 4] = COLOR_TO_INT[c]
    hyps = [Hypothesis([], np.arange(54), pins0, [])]

    for ki, kf in enumerate(keyframes):
        face = face_of[kf.face_color]
        cells = [i for i in range(9) if kf.known[i] and kf.colors[i] != "?"]
        want = np.array([COLOR_TO_INT[kf.colors[i]] for i in cells])
        gap = kf.t0 - keyframes[ki - 1].t1 if ki else 0.0
        limit = min(max_gap_moves, max(1, int(gap / min_turn_time))) if ki else 0
        new: dict[bytes, Hypothesis] = {}
        for depth in range(limit + 1):
            for h in hyps:
                perms = h.perm[seq_perm[depth]]  # (N, 54) slot -> start facelet
                for r in range(4):
                    slots = rotated_slots(face, r)[cells]
                    facelets = perms[:, slots]  # (N, len(cells))
                    known = h.pins[facelets]
                    bad = ((known >= 0) & (known != want)).sum(axis=1)
                    for idx in np.flatnonzero(bad <= max_misreads):
                        fl = facelets[idx]
                        keep = h.pins[fl] < 0
                        pins = h.pins.copy()
                        pins[fl[keep]] = want[keep]
                        # The same start facelet can't be asked to show two colors.
                        if (pins[fl[keep]] != want[keep]).any():
                            continue
                        key = perms[idx].tobytes() + pins.tobytes()
                        if not checker.consistent(pins):
                            continue
                        mv = [(m, ki) for m in seqs[depth][idx]] if depth else []
                        cand = Hypothesis(h.moves + mv, perms[idx].copy(), pins,
                                          h.rotations + [r], h.misreads + int(bad[idx]))
                        if key not in new or cand.cost < new[key].cost:
                            new[key] = cand
            if len(new) >= beam:
                break
            found = min((h.cost for h in new.values()), default=None)
            if found is not None and depth >= found - min(h.cost for h in hyps) + 1:
                break  # one level of slack beyond the shortest explanation
        if not new:
            if progress:
                print(f"keyframe {ki} ({kf}) unexplained; skipping it")
            continue
        hyps = sorted(new.values(), key=lambda h: (h.cost, -(h.pins >= 0).sum()))[:beam]
        if progress:
            print(f"keyframe {ki:2d} {kf}  hyps={len(hyps)} best={hyps[0].n_moves} moves, {hyps[0].misreads} misreads")
    return hyps


def _compose(seq: tuple[str, ...]) -> np.ndarray:
    perm = np.arange(54)
    for m in seq:
        perm = perm[move_permutation(m)]
    return perm


def pins_to_state(pins: np.ndarray, unknown: str = "?") -> str:
    return "".join(INT_TO_COLOR[p] if p >= 0 else unknown for p in pins)


# ---- backward search from a known end state ---------------------------------

@dataclass
class BackHypothesis:
    """A fully known cube state at some keyframe plus the moves after it."""

    state: np.ndarray  # (54,) int8 colors at this keyframe
    moves: list[tuple[str, int]]  # forward moves from here to the end, with the
    # index of the keyframe each move comes after
    misreads: int = 0
    skipped: int = 0

    @property
    def cost(self) -> float:
        return len(self.moves) + MISREAD_COST * self.misreads


_SEQ_CACHE: dict[int, tuple[list[tuple[str, ...]], np.ndarray]] = {}


def _seq_table(depth: int) -> tuple[list[tuple[str, ...]], np.ndarray]:
    if depth not in _SEQ_CACHE:
        seqs = _sequences(depth)
        perms = (np.array([_compose(s) for s in seqs]) if depth
                 else np.arange(54)[None]).astype(np.int16)
        _SEQ_CACHE[depth] = (seqs, perms)
    return _SEQ_CACHE[depth]


def _invert_seq(seq: tuple[str, ...]) -> list[str]:
    from .cube import invert_move

    return [invert_move(m) for m in reversed(seq)]


def state_to_ints(state: str) -> np.ndarray:
    return np.array([COLOR_TO_INT[c] for c in state], np.int8)


def search_from_end(
    keyframes: list[Keyframe],
    end_state: str,
    max_gap_moves: int = 4,
    beam: int = 40,
    max_misreads: int = 1,
    progress: bool = False,
) -> list[BackHypothesis]:
    """Walk keyframes from last to first, undoing moves from a known end state.

    Returns hypotheses at the first keyframe, best first; each one's state is
    the cube at the first keyframe (the starting state) and its moves are the
    forward move list. Keyframes no hypothesis can explain within
    max_gap_moves are skipped (counted in ``skipped``) so a misread keyframe
    can't end the search.
    """
    face_of = _scheme_faces({f: end_state[FACES.index(f) * 9 + 4] for f in FACES})
    hyps = [BackHypothesis(state_to_ints(end_state), [])]
    n = len(keyframes)
    pending_skips = 0
    for step, ki in enumerate(range(n - 1, -1, -1)):
        kf = keyframes[ki]
        if kf.face_color not in face_of:
            continue
        face = face_of[kf.face_color]
        cells = [i for i in range(9) if kf.known[i] and kf.colors[i] != "?"]
        want = np.array([COLOR_TO_INT[kf.colors[i]] for i in cells], np.int8)
        slot_sets = [rotated_slots(face, r)[cells] for r in range(4)]
        new: dict[bytes, BackHypothesis] = {}
        best_cost = None
        for depth in range(max_gap_moves + 1):
            if best_cost is not None and depth > best_cost - min(h.cost for h in hyps) + 1:
                break
            seqs, perms = _seq_table(depth)
            for h in hyps:
                states = h.state[perms]  # (N, 54): state at keyframe ki
                bad = np.min(np.stack([(states[:, s] != want).sum(axis=1) for s in slot_sets]),
                             axis=0)
                for idx in np.flatnonzero(bad <= max_misreads):
                    # states = h.state after seq; going forward from ki the cube
                    # undoes it, so the forward moves are the inverse sequence.
                    fwd = [(m, ki) for m in _invert_seq(seqs[idx])]
                    cand = BackHypothesis(states[idx].copy(), fwd + h.moves,
                                          h.misreads + int(bad[idx]), h.skipped)
                    key = cand.state.tobytes()
                    if key not in new or cand.cost < new[key].cost:
                        new[key] = cand
                    if best_cost is None or cand.cost < best_cost:
                        best_cost = cand.cost
        if not new:
            pending_skips += 1
            for h in hyps:
                h.skipped += 1
            if progress:
                print(f"kf {ki:3d} {kf}  unexplained, skipped")
            continue
        pending_skips = 0
        hyps = sorted(new.values(), key=lambda h: h.cost)[:beam]
        if progress:
            print(f"kf {ki:3d} {kf}  hyps={len(new)} best={len(hyps[0].moves)} moves "
                  f"{hyps[0].misreads} misreads")
    return hyps


# ---- segment search with an algorithm library ---------------------------------
#
# Costs are negative log probabilities (nats), so they add up along a
# hypothesis:
# * the number of turns k in a gap of T seconds is Poisson(TURN_RATE * T);
# * which turns: TURN_CHOICE_COST each, or the cost of picking one library
#   algorithm (log of the library size), which is why a burst of turns that
#   matches a known algorithm is cheap;
# * each observed sticker that disagrees with the hypothesis costs
#   MISREAD_NATS (a sticker read wrongly about 4% of the time).

TURN_RATE = 2.0  # turns per second while solving
TURN_CHOICE_COST = float(np.log(15))
MISREAD_NATS = float(-np.log(0.04 / 0.96))


@dataclass
class _StepClass:
    labels: list[tuple[str, tuple[str, ...]]]  # (label, forward moves)
    back: np.ndarray  # (N, 54) int16 permutations of the inverse moves
    nturns: np.ndarray  # (N,) turns in each candidate
    prior: float  # cost of choosing one candidate of this class

    def cost(self, gap: float) -> np.ndarray:
        return self.prior + _poisson_cost(self.nturns, TURN_RATE * max(gap, 1 / 30))

    def min_cost(self, gap: float) -> float:
        return float(self.cost(gap).min())


_LGAMMA = np.array([__import__("math").lgamma(k + 1) for k in range(200)])

# Cost of ignoring one segment's readings entirely (a misplaced grid, a face
# read across the edge between two faces). Cheaper than inventing two turns
# to go there and back.
SKIP_NATS = 9.0


def _poisson_cost(k: np.ndarray, lam: float) -> np.ndarray:
    k = np.asarray(k)
    return lam - k * np.log(lam) + _LGAMMA[np.minimum(k, 199)]


def _perm_of(moves) -> np.ndarray:
    perm = np.arange(54)
    for m in moves:
        perm = perm[move_permutation(m)]
    return perm


@lru_cache(maxsize=None)
def step_classes(use_macros: bool = True, max_turns: int = 4) -> list[_StepClass]:
    """Candidate explanations of one gap, grouped by how they are described."""
    from .algs import macro_library

    classes: list[_StepClass] = []

    def add(prior, items):
        if not items:
            return
        back = np.array([_perm_of(_invert_seq(m)) for _, m in items], np.int16)
        nturns = np.array([len(m) for _, m in items])
        classes.append(_StepClass(items, back, nturns, prior))

    for d in range(max_turns + 1):
        add(d * TURN_CHOICE_COST, [(" ".join(s), tuple(s)) for s in _sequences(d)])
    if use_macros:
        macros = [(m.name, m.moves) for m in macro_library()]
        pick = float(np.log(len(macros)))
        add(pick, macros)
        one = [(" ".join(s), tuple(s)) for s in _sequences(1)]
        mixed = [(f"{a} + {n}", ma + mm) for a, ma in one for n, mm in macros]
        mixed += [(f"{n} + {a}", mm + ma) for a, ma in one for n, mm in macros]
        add(pick + TURN_CHOICE_COST + np.log(2), mixed)
        add(2 * pick, [(f"{n1} + {n2}", m1 + m2) for n1, m1 in macros for n2, m2 in macros])
    return classes


@dataclass
class SegHypothesis:
    state: np.ndarray  # cube at this segment (int8 colors)
    steps: list[tuple[int, str, tuple[str, ...]]]  # (segment index after which
    # the moves happen, label, forward moves), in forward order
    cost: float = 0.0
    misreads: int = 0
    skipped: list[int] = field(default_factory=list)
    t_ref: float = 0.0  # start time of the last segment this hypothesis explained

    @property
    def moves(self) -> list[str]:
        return [m for _, _, mv in self.steps for m in mv]


def neighbour_across(face: str, r: int, side: int) -> str:
    """Cube face beyond a side (0 top, 1 right, 2 bottom, 3 left) of a face
    reading that is the face rotated r quarter turns on screen."""
    from .observe import SIDE_CELLS

    slot = int(rotated_slots(face, r)[SIDE_CELLS[side]])
    for e in EDGE_SLOTS:
        if slot in e:
            other = e[0] if e[1] == slot else e[1]
            return FACES[other // 9]
    raise ValueError("not an edge slot")


def allowed_rotations(seg, color: str, face_of) -> list[int]:
    """Rotations of a face reading consistent with the faces seen beside it."""
    rots = [0, 1, 2, 3]
    for ca, side, cb in getattr(seg, "adjacent", ()):
        if ca != color or cb not in face_of:
            continue
        ok = [r for r in rots if neighbour_across(face_of[ca], r, side) == face_of[cb]]
        if ok:
            rots = ok
    return rots


def _segment_obs(seg, face_of, min_known: int = 5):
    """[(slots per allowed rotation (R, k), wanted colors (k,))] for each face."""
    obs = []
    for color, fo in seg.faces.items():
        if color not in face_of:
            continue
        cells = [i for i in range(9) if fo.known[i] and fo.colors[i] != "?" and i != 4]
        if len(cells) < min_known:
            continue
        want = np.array([COLOR_TO_INT[fo.colors[i]] for i in cells], np.int8)
        rots = allowed_rotations(seg, color, face_of)
        slots = np.stack([rotated_slots(face_of[color], r)[cells] for r in rots])
        obs.append((slots, want))
    return obs


def _mismatches(states: np.ndarray, obs) -> np.ndarray:
    total = np.zeros(len(states), np.int32)
    for slots, want in obs:
        per_rot = np.stack([(states[:, s] != want).sum(axis=1) for s in slots])
        total += per_rot.min(axis=0)
    return total


def search_segments_from_end(segments, end_state: str, **kw) -> list[SegHypothesis]:
    """Backward search from a known end state (see beam_search)."""
    return beam_search(segments, end_state, forward=False, **kw)[-1]


def search_segments_from_start(segments, start_state: str, **kw) -> list[SegHypothesis]:
    """Forward search from a known start state (see beam_search)."""
    return beam_search(segments, start_state, forward=True, **kw)[-1]


@lru_cache(maxsize=None)
def _macro_names() -> dict[tuple[str, ...], str]:
    from .algs import macro_library

    return {m.moves: m.name for m in macro_library()}


def beam_search(
    segments,
    known_state: str,
    forward: bool,
    beam: int = 30,
    max_misreads_per_face: int = 2,
    use_macros: bool = True,
    slack: float = 3.0,
    first: int | None = None,
    last: int | None = None,
    progress: bool = False,
) -> list[list[SegHypothesis]]:
    """Explain segments one by one, starting from a fully known cube.

    forward=False walks from the last segment back to the first, undoing
    moves from known_state (the solved end). forward=True walks from the
    first segment onwards, applying moves to known_state (the scramble).
    Each hypothesis is a fully known cube at the current segment; for each
    segment it tries the candidate step classes cheapest first, keeps the
    best ``beam`` hypotheses, and may skip a segment at SKIP_NATS.

    Returns the beam after every processed segment, in processing order, so
    forward and backward runs can be matched segment by segment. Each
    hypothesis's ``steps`` are always in forward time order.
    """
    face_of = _scheme_faces({f: known_state[FACES.index(f) * 9 + 4] for f in FACES})
    classes = step_classes(use_macros)
    names = _macro_names()
    first = 0 if first is None else first
    last = len(segments) - 1 if last is None else last
    order = range(first, last + 1) if forward else range(last, first - 1, -1)
    t0 = segments[first].t0 if forward else segments[last].t1
    hyps = [SegHypothesis(state_to_ints(known_state), [], t_ref=t0)]
    history: list[list[SegHypothesis]] = []
    for si in order:
        seg = segments[si]
        obs = _segment_obs(seg, face_of)
        if not obs:
            history.append(hyps)
            continue
        allowed = max_misreads_per_face * len(obs)
        new: dict[bytes, SegHypothesis] = {}
        best = None
        for h in hyps:
            gap = (seg.t0 - h.t_ref) if forward else (h.t_ref - seg.t1)
            lbs = sorted(((c.min_cost(gap), c) for c in classes), key=lambda x: x[0])
            for lb, cls in lbs:
                if best is not None and h.cost + lb > best + slack:
                    break
                states = h.state[cls.back]
                bad = _mismatches(states, obs)
                hits = np.flatnonzero(bad <= allowed)
                if not len(hits):
                    continue
                step_cost = cls.prior + _poisson_cost(cls.nturns[hits], TURN_RATE * max(gap, 1 / 30))
                for idx, sc in zip(hits, step_cost):
                    label, fwd = cls.labels[idx]
                    cost = h.cost + float(sc) + MISREAD_NATS * int(bad[idx])
                    key = states[idx].tobytes()
                    if key in new and new[key].cost <= cost:
                        continue
                    if forward:
                        # back[idx] applies the inverse of fwd, which is what
                        # happened going forward in time.
                        moves = tuple(_invert_seq(fwd))
                        lab = names.get(moves, " ".join(moves)) if fwd else ""
                        steps = h.steps + ([(si, lab, moves)] if moves else [])
                    else:
                        steps = ([(si, label, fwd)] if fwd else []) + h.steps
                    t_ref = seg.t1 if forward else seg.t0
                    new[key] = SegHypothesis(states[idx].copy(), steps, cost,
                                             h.misreads + int(bad[idx]), list(h.skipped), t_ref)
                    if best is None or cost < best:
                        best = cost
        # Any segment may be ignored, at a price, so one bad reading can't
        # force invented turns.
        for h in hyps:
            key = h.state.tobytes()
            cost = h.cost + SKIP_NATS
            if key not in new or new[key].cost > cost:
                new[key] = SegHypothesis(h.state, h.steps, cost, h.misreads,
                                         h.skipped + [si], h.t_ref)
        hyps = sorted(new.values(), key=lambda h: h.cost)[:beam]
        history.append(hyps)
        if progress:
            b = hyps[0]
            tag = "SKIP" if b.skipped and b.skipped[-1] == si else "-"
            print(f"{'F' if forward else 'B'} seg {si:3d} {seg}  n={len(new)} cost={b.cost:.1f} "
                  f"moves={len(b.moves)} mis={b.misreads} skip={len(b.skipped)} {tag}", flush=True)
    return history
