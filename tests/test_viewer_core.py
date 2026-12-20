"""The viewer's JavaScript cube (viewer/cube-core.js) must agree with rubiks.cube."""

import json
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from rubiks.cube import Cube

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "viewer" / "cube-core.js"
TOKENS = [
    b + s
    for b in ["U", "D", "L", "R", "F", "B", "M", "E", "S", "u", "d", "l", "r", "f", "b",
              "Uw", "Rw", "x", "y", "z"]
    for s in ["", "'", "2"]
]

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def _run_js(algs: list[list[str]]) -> list[str]:
    script = (
        f"const C = require({json.dumps(str(CORE))});"
        "const algs = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "console.log(JSON.stringify(algs.map(a => C.applyAlg(C.solvedState(), a))));"
    )
    out = subprocess.run(
        ["node", "-e", script], input=json.dumps(algs), capture_output=True, text=True, check=True
    )
    return json.loads(out.stdout)


def test_single_moves_match_python():
    algs = [[t] for t in TOKENS]
    assert _run_js(algs) == [Cube().apply(a).state for a in algs]


def test_random_algs_match_python():
    rng = random.Random(7)
    algs = [[rng.choice(TOKENS) for _ in range(rng.randint(1, 40))] for _ in range(200)]
    assert _run_js(algs) == [Cube().apply(a).state for a in algs]
