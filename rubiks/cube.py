"""3x3 Rubik's Cube simulator.

State is a 54-character facelet string in URFDLB face order (the Kociemba
convention). Each face is read row by row as you look straight at it:

* U: back edge at the top, front edge at the bottom.
* R, F, L, B: U face at the top.
* D: front edge at the top, back edge at the bottom.

Index layout (face offset + 0..8)::

                 U0 U1 U2
                 U3 U4 U5
                 U6 U7 U8
    L36 L37 L38  F18 F19 F20  R9  R10 R11  B45 B46 B47
    L39 L40 L41  F21 F22 F23  R12 R13 R14  B48 B49 B50
    L42 L43 L44  F24 F25 F26  R15 R16 R17  B51 B52 B53
                 D27 D28 D29
                 D30 D31 D32
                 D33 D34 D35

The characters are sticker colors (``W Y G B R O`` by default), so a state
describes what is physically visible in the current holding orientation.
Whole-cube rotations (x, y, z) change which colors sit on which face slot,
exactly like turning the cube in your hands.

Supported moves: face turns ``U D L R F B``, slices ``M E S``, wide turns
``u d l r f b`` and ``Uw Dw Lw Rw Fw Bw``, rotations ``x y z``, each with an
optional ``'`` (counter-clockwise) or ``2`` (half turn) suffix.
"""

from __future__ import annotations

import re
from collections import Counter
from functools import lru_cache
from typing import Iterable

import numpy as np

FACES = "URFDLB"
SOLVED_COLORS = {"U": "W", "R": "R", "F": "G", "D": "Y", "L": "O", "B": "B"}
COLORS = "WYGBRO"

# Axis vectors: x points to R, y points to U, z points to F.
_NORMAL = {
    "U": (0, 1, 0),
    "R": (1, 0, 0),
    "F": (0, 0, 1),
    "D": (0, -1, 0),
    "L": (-1, 0, 0),
    "B": (0, 0, -1),
}
# (right, down) screen directions for each face when looking straight at it.
_SCREEN = {
    "U": ((1, 0, 0), (0, 0, 1)),
    "R": ((0, 0, -1), (0, -1, 0)),
    "F": ((1, 0, 0), (0, -1, 0)),
    "D": ((1, 0, 0), (0, 0, -1)),
    "L": ((0, 0, 1), (0, -1, 0)),
    "B": ((-1, 0, 0), (0, -1, 0)),
}


def _sticker_geometry() -> tuple[np.ndarray, np.ndarray]:
    """Return (positions, normals), each shaped (54, 3), in facelet order."""
    pos, nor = [], []
    for f in FACES:
        n = np.array(_NORMAL[f])
        right, down = (np.array(v) for v in _SCREEN[f])
        for r in range(3):
            for c in range(3):
                pos.append(n + (c - 1) * right + (r - 1) * down)
                nor.append(n)
    return np.array(pos), np.array(nor)


POSITIONS, NORMALS = _sticker_geometry()
_INDEX = {
    (tuple(p), tuple(n)): i for i, (p, n) in enumerate(zip(POSITIONS, NORMALS))
}


def _rotation_matrix(axis: tuple[int, int, int], quarter_turns: int) -> np.ndarray:
    """Rotation by quarter_turns * 90 degrees about axis (right-hand rule)."""
    k = quarter_turns % 4
    a = np.array(axis)
    # Rodrigues for exact integer angles.
    cos = [1, 0, -1, 0][k]
    sin = [0, 1, 0, -1][k]
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return (np.eye(3, dtype=int) * cos + sin * K + (1 - cos) * np.outer(a, a)).astype(int)


# Base moves: (axis of the face whose clockwise direction it follows, layers).
# layers are the values of position . axis that turn.
_BASE = {
    "U": ("U", (1,)),
    "D": ("D", (1,)),
    "R": ("R", (1,)),
    "L": ("L", (1,)),
    "F": ("F", (1,)),
    "B": ("B", (1,)),
    "M": ("L", (0,)),
    "E": ("D", (0,)),
    "S": ("F", (0,)),
    "u": ("U", (1, 0)),
    "d": ("D", (1, 0)),
    "r": ("R", (1, 0)),
    "l": ("L", (1, 0)),
    "f": ("F", (1, 0)),
    "b": ("B", (1, 0)),
    "x": ("R", (1, 0, -1)),
    "y": ("U", (1, 0, -1)),
    "z": ("F", (1, 0, -1)),
}
ROTATIONS = ("x", "y", "z")


@lru_cache(maxsize=None)
def _base_permutation(base: str) -> np.ndarray:
    """perm such that new_state[i] = old_state[perm[i]] for one clockwise turn."""
    face, layers = _BASE[base]
    axis = _NORMAL[face]
    # Clockwise when looking at the face = negative rotation about its normal.
    rot = _rotation_matrix(axis, -1)
    perm = np.arange(54)
    for i, (p, n) in enumerate(zip(POSITIONS, NORMALS)):
        if int(np.dot(p, axis)) in layers:
            j = _INDEX[(tuple(rot @ p), tuple(rot @ n))]
            perm[j] = i
    return perm


_MOVE_RE = re.compile(r"^([UDLRFB]w|[UDLRFBMESudlrfbxyz])(2'|2|'|)$")


def parse_move(token: str) -> tuple[str, int]:
    """Parse a move token into (base, quarter turns clockwise in 1..3)."""
    m = _MOVE_RE.match(token)
    if not m:
        raise ValueError(f"Unknown move: {token!r}")
    base, suffix = m.groups()
    if base.endswith("w"):
        base = base[0].lower()
    turns = {"": 1, "'": 3, "2": 2, "2'": 2}[suffix]
    return base, turns


def format_move(base: str, turns: int) -> str:
    turns %= 4
    if turns == 0:
        return ""
    return base + {1: "", 2: "2", 3: "'"}[turns]


@lru_cache(maxsize=None)
def move_permutation(token: str) -> np.ndarray:
    base, turns = parse_move(token)
    perm = np.arange(54)
    p1 = _base_permutation(base)
    for _ in range(turns):
        perm = perm[p1]
    return perm


def parse_alg(alg: str | Iterable[str]) -> list[str]:
    """Split an algorithm string like "R U R' U'" into normalised tokens."""
    if isinstance(alg, str):
        alg = alg.replace("(", " ").replace(")", " ").replace("’", "'").split()
    out = []
    for tok in alg:
        base, turns = parse_move(tok)
        out.append(format_move(base, turns))
    return out


def invert_move(token: str) -> str:
    base, turns = parse_move(token)
    return format_move(base, -turns)


def invert_alg(alg: str | Iterable[str]) -> list[str]:
    return [invert_move(t) for t in reversed(parse_alg(alg))]


def is_rotation(token: str) -> bool:
    return parse_move(token)[0] in ROTATIONS


class Cube:
    """A cube state that can be turned and compared."""

    def __init__(self, state: str | None = None):
        if state is None:
            state = "".join(SOLVED_COLORS[f] * 9 for f in FACES)
        state = state.replace(" ", "").replace("\n", "")
        if len(state) != 54:
            raise ValueError(f"State must have 54 facelets, got {len(state)}")
        self._s = np.array(list(state))

    @classmethod
    def solved(cls, scheme: dict[str, str] | None = None) -> "Cube":
        scheme = scheme or SOLVED_COLORS
        return cls("".join(scheme[f] * 9 for f in FACES))

    @property
    def state(self) -> str:
        return "".join(self._s)

    def copy(self) -> "Cube":
        c = Cube.__new__(Cube)
        c._s = self._s.copy()
        return c

    def move(self, token: str) -> "Cube":
        self._s = self._s[move_permutation(token)]
        return self

    def apply(self, alg: str | Iterable[str]) -> "Cube":
        for tok in parse_alg(alg):
            self.move(tok)
        return self

    def face(self, f: str) -> str:
        i = FACES.index(f) * 9
        return self.state[i : i + 9]

    def centers(self) -> dict[str, str]:
        return {f: self._s[FACES.index(f) * 9 + 4] for f in FACES}

    def is_solved(self) -> bool:
        """Solved in any orientation: every face is one color."""
        return all(len(set(self.face(f))) == 1 for f in FACES)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Cube) and self.state == other.state

    def __hash__(self) -> int:
        return hash(self.state)

    def __repr__(self) -> str:
        return f"Cube({self.state!r})"

    def net(self) -> str:
        """ASCII net for debugging."""
        f = {k: self.face(k) for k in FACES}
        rows = []
        for r in range(3):
            rows.append("      " + " ".join(f["U"][3 * r : 3 * r + 3]))
        for r in range(3):
            rows.append(
                "  ".join(" ".join(f[k][3 * r : 3 * r + 3]) for k in "LFRB")
            )
        for r in range(3):
            rows.append("      " + " ".join(f["D"][3 * r : 3 * r + 3]))
        return "\n".join(rows)


def _pieces() -> tuple[list[tuple[int, ...]], list[tuple[int, ...]]]:
    """Group facelet indices by cubie position into corners and edges."""
    groups: dict[tuple[int, ...], list[int]] = {}
    for i, p in enumerate(POSITIONS):
        groups.setdefault(tuple(p), []).append(i)
    corners = [tuple(g) for g in groups.values() if len(g) == 3]
    edges = [tuple(g) for g in groups.values() if len(g) == 2]
    return corners, edges


CORNERS, EDGES = _pieces()


def validate_state(state: str) -> list[str]:
    """Return a list of problems with a color state (empty means it looks valid).

    Checks color counts, distinct centers and that every corner and edge is a
    real piece of the cube. It does not check twist/flip/permutation parity.
    """
    problems = []
    counts = Counter(state)
    if len(counts) != 6 or any(v != 9 for v in counts.values()):
        problems.append(f"color counts are {dict(counts)}, expected 9 of each of 6 colors")
        return problems
    cube = Cube(state)
    centers = cube.centers()
    if len(set(centers.values())) != 6:
        problems.append("centers are not six distinct colors")
        return problems
    solved = Cube.solved(centers)
    want_c = Counter(frozenset(solved.state[i] for i in c) for c in CORNERS)
    have_c = Counter(frozenset(state[i] for i in c) for c in CORNERS)
    if want_c != have_c:
        problems.append("corner pieces do not match the center color scheme")
    want_e = Counter(frozenset(solved.state[i] for i in e) for e in EDGES)
    have_e = Counter(frozenset(state[i] for i in e) for e in EDGES)
    if want_e != have_e:
        problems.append("edge pieces do not match the center color scheme")
    return problems


def _ud_fb_rank(face: str) -> int:
    return {"U": 0, "D": 0, "F": 1, "B": 1}.get(face, 2)


def is_solvable(state: str) -> bool:
    """True if the state can be reached from solved by turning faces.

    Checks the pieces (validate_state), corner twist sum (mod 3), edge flip
    sum (mod 2) and that corner and edge permutation parities agree.
    """
    if validate_state(state):
        return False
    centers = Cube(state).centers()
    color_face = {c: f for f, c in centers.items()}
    solved = Cube.solved(centers).state

    def slot_order(slot):
        # Reference facelet first: U/D facelet, else F/B facelet.
        return sorted(slot, key=lambda i: _ud_fb_rank(FACES[i // 9]))

    def analyse(slots):
        home = {frozenset(solved[i] for i in s): k for k, s in enumerate(slots)}
        perm, ori = [], []
        for s in slots:
            s = slot_order(s)
            colors = [state[i] for i in s]
            perm.append(home[frozenset(colors)])
            ranks = [_ud_fb_rank(color_face[c]) for c in colors]
            ori.append(ranks.index(min(ranks)))
        return perm, ori

    def parity(p):
        p, seen, par = list(p), set(), 0
        for i in range(len(p)):
            if i in seen:
                continue
            j, n = i, 0
            while j not in seen:
                seen.add(j)
                j = p[j]
                n += 1
            par ^= (n - 1) & 1
        return par

    cp, _ = analyse(CORNERS)
    ep, eo = analyse(EDGES)
    # Corner twist: index of the U/D sticker within the slot read clockwise.
    twist = 0
    for s in CORNERS:
        s = _clockwise(s)
        colors = [state[i] for i in s]
        ranks = [_ud_fb_rank(color_face[c]) for c in colors]
        twist += ranks.index(0)
    return twist % 3 == 0 and sum(eo) % 2 == 0 and parity(cp) == parity(ep)


def _clockwise(slot) -> list[int]:
    """Corner facelets starting at its U/D facelet, then clockwise around the corner."""
    s = sorted(slot, key=lambda i: _ud_fb_rank(FACES[i // 9]))
    ud, x, y = s
    p = POSITIONS[ud]
    n = [NORMALS[i] for i in (ud, x, y)]
    # Clockwise seen from outside the corner: (n_ud x n_x) . corner position > 0
    # means x comes after ud when going counter-clockwise, so swap.
    if np.dot(np.cross(n[0], n[1]), p) > 0:
        return [ud, y, x]
    return [ud, x, y]
