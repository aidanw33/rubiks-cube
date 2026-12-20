import random

import pytest

from rubiks.cube import (
    CORNERS,
    EDGES,
    Cube,
    invert_alg,
    parse_alg,
    validate_state,
)

ALL = [b + s for b in "UDLRFBMESudlrfbxyz" for s in ("", "'", "2")]


def test_solved_net():
    c = Cube()
    assert c.face("U") == "W" * 9
    assert c.face("F") == "G" * 9
    assert c.is_solved()


@pytest.mark.parametrize("m", ALL)
def test_four_quarter_turns_is_identity(m):
    base = m.rstrip("'2")
    assert Cube().apply([base] * 4) == Cube()


@pytest.mark.parametrize("m", ALL)
def test_inverse(m):
    c = Cube().apply("R U2 F' L D B2")
    assert c.copy().apply([m]).apply(invert_alg([m])) == c


def test_r_moves_front_column_up():
    c = Cube().apply("R")
    # Right column of U now shows front's color.
    assert [c.face("U")[i] for i in (2, 5, 8)] == ["G"] * 3
    assert [c.face("F")[i] for i in (2, 5, 8)] == ["Y"] * 3
    assert c.face("R") == "R" * 9


def test_u_moves_front_row_left():
    c = Cube().apply("U")
    assert c.face("F")[:3] == "RRR"
    assert c.face("L")[:3] == "GGG"


def test_rotation_identities():
    assert Cube().apply("x") == Cube().apply("R M' L'")
    assert Cube().apply("y") == Cube().apply("U E' D'")
    assert Cube().apply("z") == Cube().apply("F S B'")
    assert Cube().apply("r") == Cube().apply("R M'")
    assert Cube().apply("Rw") == Cube().apply("r")


def test_x_rotation_brings_front_to_top():
    c = Cube().apply("x")
    assert c.centers() == {"U": "G", "F": "Y", "D": "B", "B": "W", "R": "R", "L": "O"}
    assert c.is_solved()


def test_sexy_move_order_six():
    assert Cube().apply("R U R' U' " * 6) == Cube()


def test_superflip_has_order_two():
    superflip = "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2"
    c = Cube().apply(superflip)
    assert c != Cube()
    assert all(c.face(f)[4] == Cube().face(f)[4] for f in "URFDLB")
    assert c.apply(superflip) == Cube()


def test_parse_alg_normalises():
    assert parse_alg("R U' R2' (F Rw) x’") == ["R", "U'", "R2", "F", "r", "x'"]
    with pytest.raises(ValueError):
        parse_alg("Q")


def test_pieces():
    assert len(CORNERS) == 8 and len(EDGES) == 12


def test_validate_scrambles():
    rng = random.Random(0)
    for _ in range(20):
        alg = rng.choices(ALL, k=30)
        assert validate_state(Cube().apply(alg).state) == []


def test_validate_catches_bad_sticker():
    s = list(Cube().apply("R U F").state)
    s[0], s[1] = s[1], s[0]
    s[9] = "W"
    assert validate_state("".join(s))
