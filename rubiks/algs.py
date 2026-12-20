"""A library of common algorithms, in every orientation, for the move search.

People solve with memorised sequences (triggers, F2L inserts, OLL/PLL
algorithms) executed quickly, often while the hands hide the cube. Treating
a whole sequence as one search step lets the search bridge a stretch of
video where 6-15 turns happen without a clear view.

Everything is expressed in the center-fixed frame used by the tracker, so an
algorithm done while holding the cube in any of the 24 orientations becomes
a plain sequence of face turns (``y R y'`` is ``B``).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .cube import FACES, invert_alg, move_permutation, parse_alg, parse_move, format_move

# Algorithms written as usually taught (right hand, standard grip).
BASE_ALGS: dict[str, str] = {
    # Triggers and inserts
    "sexy": "R U R' U'",
    "reverse sexy": "U R U' R'",
    "sledgehammer": "R' F R F'",
    "hedgeslammer": "F R' F' R",
    "insert": "R U R'",
    "insert'": "R U' R'",
    "insert2": "R U2 R'",
    # Beginner layer-by-layer
    "beginner F2L edge": "U R U' R' U' F' U F",
    "D corner twist": "R' D' R D",
    "D corner twist x2": "R' D' R D R' D' R D",
    "D corner twist x4": "R' D' R D R' D' R D R' D' R D R' D' R D",
    "sexy x2": "R U R' U' R U R' U'",
    "sexy x3": "R U R' U' R U R' U' R U R' U'",
    "beginner corner perm": "U R U' L' U R' U' L",
    # Edge orientation / OLL
    "OLL line": "F R U R' U' F'",
    "OLL L": "F U R U' R' F'",
    "Sune": "R U R' U R U2 R'",
    "Antisune": "R U2 R' U' R U' R'",
    "H OLL": "R U R' U R U' R' U R U2 R'",
    "Pi OLL": "R U2 R2 U' R2 U' R2 U2 R",
    # PLL
    "Ua perm": "R U' R U R U R U' R' U' R2",
    "Ub perm": "R2 U R U R' U' R' U' R' U R'",
    "T perm": "R U R' U' R' F R2 U' R' U' R U R' F'",
    "J perm": "R U R' F' R U R' U' R' F R2 U' R'",
    "Y perm": "F R U' R' U' R U R' F' R U R' U' R' F R F'",
    "Aa perm": "R' F R' B2 R F' R' B2 R2",
    "H perm": "R2 U2 R U2 R2 U2 R2 U2 R U2 R2",
    "Z perm": "R' U' R U' R U R U' R' U R U R2 U' R'",
}


def _whole_cube_rotations() -> list[str]:
    """24 rotation sequences, one per orientation."""
    from .cube import Cube

    seen: dict[str, str] = {Cube().state: ""}
    frontier = [""]
    while frontier:
        nxt = []
        for r in frontier:
            for m in ("x", "y", "z"):
                seq = (r + " " + m).strip()
                st = Cube().apply(seq).state
                if st not in seen:
                    seen[st] = seq
                    nxt.append(seq)
        frontier = nxt
    return list(seen.values())


@lru_cache(maxsize=None)
def _face_turn_by_perm() -> dict[bytes, str]:
    out = {}
    for f in "UDLRFB":
        for s in ("", "'", "2"):
            out[move_permutation(f + s).tobytes()] = f + s
    return out


def conjugate(alg: str, rotation: str) -> list[str]:
    """The face turns equivalent to doing alg while holding the cube turned by rotation."""
    table = _face_turn_by_perm()
    out = []
    rot = parse_alg(rotation)
    rot_inv = invert_alg(rot)
    for tok in parse_alg(alg):
        if parse_move(tok)[0] in "xyz":
            continue  # net rotation of library algs is zero; centers are fixed
        perm = np.arange(54)
        for m in rot + [tok] + rot_inv:
            perm = perm[move_permutation(m)]
        out.append(table[perm.tobytes()])
    return out


def mirror(alg: str) -> str:
    """Left-hand mirror (reflect through the M plane)."""
    out = []
    for tok in parse_alg(alg):
        base, turns = parse_move(tok)
        base = {"R": "L", "L": "R", "r": "l", "l": "r"}.get(base, base)
        if base == "x":
            out.append(format_move(base, turns))  # x is unchanged by an M-plane mirror
        else:
            out.append(format_move(base, -turns))
    return " ".join(out)


@dataclass(frozen=True)
class Macro:
    name: str
    moves: tuple[str, ...]


@lru_cache(maxsize=None)
def macro_library() -> list[Macro]:
    """Every library algorithm, its inverse and mirror, in all 24 orientations,
    as face-turn sequences, with duplicates (same permutation) removed."""
    variants: dict[str, str] = {}
    for name, alg in BASE_ALGS.items():
        variants[name] = alg
        variants[name + " inverse"] = " ".join(invert_alg(alg))
        m = mirror(alg)
        variants[name + " (left)"] = m
        variants[name + " (left) inverse"] = " ".join(invert_alg(m))
    seen: set[bytes] = set()
    macros = []
    for rot in _whole_cube_rotations():
        for name, alg in variants.items():
            moves = tuple(conjugate(alg, rot))
            perm = np.arange(54)
            for m in moves:
                perm = perm[move_permutation(m)]
            key = perm.tobytes()
            if key in seen:
                continue
            seen.add(key)
            macros.append(Macro(name, moves))
    return macros


def face_letters() -> str:
    return FACES
