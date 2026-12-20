from rubiks.cube import Cube
from rubiks.solvefile import Move, Phase, SolveFile


def _sample():
    scramble = "D2 F' R U2 L B' D R2 F2 U"
    start = Cube().apply(scramble).state
    moves = [Move(m, t=0.5 * i, frame=15 * i) for i, m in enumerate("y' F R' D2 x".split())]
    return SolveFile(start_state=start, moves=moves, source={"video": "a.mov", "fps": 30})


def test_round_trip(tmp_path):
    sf = _sample().fill_states()
    sf.phases.append(Phase("cross", 0, 4))
    p = tmp_path / "s.json"
    sf.save(p)
    back = SolveFile.load(p)
    assert back.to_json() == sf.to_json()
    assert back.check() == []


def test_start_from_end():
    sf = _sample().fill_states()
    rev = SolveFile(end_state=sf.end_state, moves=sf.moves).fill_states()
    assert rev.start_state == sf.start_state


def test_check_finds_mismatch():
    sf = _sample().fill_states()
    sf.moves.append(Move("R"))
    assert sf.check()


def test_turn_count_skips_rotations():
    sf = _sample()
    assert sf.turn_count() == 3
    assert sf.alg_string(include_rotations=False) == "F R' D2"
