import sys
sys.path.insert(0,'/home/user/rubiks-cube')
import numpy as np
from rubiks.cube import Cube, CORNERS, EDGES

SOLVED = Cube().state
COLOR_FACE = {SOLVED[9*i+4]: f for i, f in enumerate("URFDLB")}


def origins(state):
    o = np.arange(54)
    for pieces in (CORNERS, EDGES):
        lookup = {frozenset(SOLVED[q] for q in qs): qs for qs in pieces}
        for ps in pieces:
            cols = [state[p] for p in ps]
            qs = lookup[frozenset(cols)]
            for j, p in enumerate(ps):
                o[p] = next(q for q in qs if SOLVED[q] == cols[j])
    return o


def bridge(a, b, max_len=21, timeout=2.0):
    import twophase.solver as sv
    if a == b:
        return []
    oa, ob = origins(a), origins(b)
    invb = np.argsort(ob)
    r = "".join(SOLVED[invb[oa[j]]] for j in range(54))
    facelets = "".join(COLOR_FACE[c] for c in r)
    sol = sv.solve(facelets, max_len, timeout)
    moves = []
    for tok in sol.split("(")[0].split():
        f, n = tok[0], int(tok[1])
        moves.append(f + {1: "", 2: "2", 3: "'"}[n])
    for cand in (moves,):
        if Cube(a).apply(" ".join(cand)).state == b:
            return cand
    raise RuntimeError("bridge check failed")


if __name__ == "__main__":
    import random
    rnd = random.Random(3)
    a = Cube().apply(" ".join(rnd.choice("URFDLB") + rnd.choice(["", "'", "2"]) for _ in range(25))).state
    m = " ".join(rnd.choice("URFDLB") + rnd.choice(["", "'", "2"]) for _ in range(9))
    b = Cube(a).apply(m).state
    print(m, "->", bridge(a, b))
