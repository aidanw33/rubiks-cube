import random

from rubiks.cube import Cube, invert_alg
from rubiks.lastlayer import last_layer_states
from rubiks.observe import FaceObs, Segment
from rubiks.reconstruct import _simplify_tail, ends_solved, healthy_until
from rubiks.track import rotated_slots
from rubiks.vocab import align, build_vocab

SCHEME = {"U": "W", "D": "Y", "F": "G", "B": "B", "R": "R", "L": "O"}


def _seg(t, cube, face, r=0):
    colors = "".join(cube.state[s] for s in rotated_slots(face, r))
    return Segment(0, 0, t, t + 0.15, {SCHEME[face]: FaceObs(colors, [True] * 9, 5)}, 5)


def test_last_layer_states_keep_first_two_layers():
    A = last_layer_states()
    assert len(A) == 62208
    assert (A[:, :9] == 0).all()  # white face
    for f in (9, 18, 36, 45):  # R, F, L, B: top two rows solved
        assert (A[:, f:f + 6] == A[:, f + 4:f + 5]).all()


def test_vocabulary_alignment_follows_algorithms_mid_way():
    vocab = build_vocab(("Sune", "Antisune"))
    rnd = random.Random(3)
    seqs = [s for s, n in zip(vocab.seqs, vocab.names) if n.startswith("Sune") and "after" not in n]
    alg = list(rnd.choice(seqs))
    start = Cube().apply(" ".join(invert_alg(alg))).state
    # Readings of the D and F faces after every two moves of the algorithm.
    cube, t, segs = Cube(start), 0.0, [_seg(0.0, Cube(start), "D"), _seg(0.05, Cube(start), "F")]
    for k, m in enumerate(alg):
        cube = cube.apply(m)
        t += 0.25
        if k % 2 == 1 or k == len(alg) - 1:
            segs.append(_seg(t, cube, "F" if k % 4 == 1 else "D", r=k % 4))
    res = align(segs, [(start, 0.0)], 0, len(segs) - 1, vocab, beam=200)
    best = res.final[0]
    moves = [m for _, _, q in res.steps(best) for m in q]
    assert Cube(start).apply(" ".join(moves)).is_solved()


def test_simplify_tail_cuts_turns_that_cancel():
    start = Cube().apply("D2").state
    moves = ["D2", "U", "B", "U'", "B'", "B", "U", "B'", "U'"]
    out = _simplify_tail(moves, start)
    assert Cube(start).apply(" ".join(out)).state == Cube(start).apply(" ".join(moves)).state
    assert out == ["D2"]


def test_healthy_until_finds_where_misreads_take_off():
    pts = [(i, i * 0.5, int(i * 0.5 * 0.6)) for i in range(60)]  # 0.6 misreads/s for 30s
    m0 = pts[-1][2]
    pts += [(60 + i, 30 + i * 0.5, m0 + int(i * 0.5 * 3)) for i in range(1, 30)]  # then 3/s
    k = healthy_until(pts)
    assert 20 <= pts[k][1] <= 31


def test_ends_solved_accepts_straddled_readings():
    cube = Cube()
    segs = [_seg(0.0, Cube().apply("R U"), "F"), _seg(5.0, cube, "F"), _seg(5.2, cube, "R")]
    # a grid one column off the green face: two green columns and a red one
    segs.append(Segment(0, 0, 5.4, 5.6, {"G": FaceObs("GGRGGRGGR", [True] * 9, 9)}, 9))
    assert ends_solved(segs)
    scrambled = Cube().apply("R U F' L2")
    assert not ends_solved([_seg(5.0, scrambled, "F"), _seg(5.2, scrambled, "R"), _seg(5.4, scrambled, "U")])
