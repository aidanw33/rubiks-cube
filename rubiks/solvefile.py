"""Solve file: a starting state plus a timed move list.

A solve file is JSON::

    {
      "format": "rubiks-solve",
      "version": 1,
      "source": {"video": "solve.mov", "fps": 30.0, "frames": 652},
      "start_state": "<54 facelets, URFDLB order, color letters>",
      "end_state":   "<54 facelets after all moves>",
      "moves": [
        {"move": "R", "t": 1.23, "frame": 37, "confidence": 0.92, "source": "vision"},
        {"move": "y'", "t": 1.80, "frame": 54}
      ],
      "phases": [{"name": "cross", "start_move": 0, "end_move": 7}],
      "notes": "free text"
    }

States are color letters (``W Y G B R O``) in the cube's holding orientation
at that moment, so the start state says which color faced the camera (F) and
which faced up (U) when the solve began. Whole-cube rotations (x, y, z) are
ordinary entries in ``moves`` so the orientation is always recoverable.

Only ``move`` is required in a move entry. ``t`` is seconds from the start
of the video, ``frame`` the frame index, ``confidence`` a 0..1 score from the
detector, and ``source`` says how the move was found (``vision``,
``search``, ``manual``...). ``duration`` is how long the turn takes, in
seconds from ``t``.

Either state can be left out when unknown, and filled in from the other by
replaying the moves forwards or backwards (``fill_states``).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .cube import Cube, invert_alg, is_rotation, parse_alg, validate_state

FORMAT = "rubiks-solve"
VERSION = 1


@dataclass
class Move:
    move: str
    t: float | None = None
    frame: int | None = None
    confidence: float | None = None
    source: str | None = None
    duration: float | None = None

    def to_json(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass
class Phase:
    name: str
    start_move: int
    end_move: int


@dataclass
class SolveFile:
    start_state: str | None = None
    end_state: str | None = None
    moves: list[Move] = field(default_factory=list)
    source: dict[str, Any] = field(default_factory=dict)
    phases: list[Phase] = field(default_factory=list)
    notes: str = ""

    # ---- move helpers -------------------------------------------------

    @property
    def alg(self) -> list[str]:
        return [m.move for m in self.moves]

    def alg_string(self, include_rotations: bool = True) -> str:
        return " ".join(
            m for m in self.alg if include_rotations or not is_rotation(m)
        )

    def turn_count(self) -> int:
        """Number of turns, not counting whole-cube rotations (HTM-ish)."""
        return sum(1 for m in self.alg if not is_rotation(m))

    # ---- state helpers ------------------------------------------------

    def fill_states(self) -> "SolveFile":
        """Compute whichever of start/end state is missing from the other."""
        if self.start_state and not self.end_state:
            self.end_state = Cube(self.start_state).apply(self.alg).state
        elif self.end_state and not self.start_state:
            self.start_state = Cube(self.end_state).apply(invert_alg(self.alg)).state
        return self

    def check(self) -> list[str]:
        """Return a list of problems (empty means consistent)."""
        problems = []
        for m in self.moves:
            try:
                parse_alg([m.move])
            except ValueError as e:
                problems.append(str(e))
        if problems:
            return problems
        for name in ("start_state", "end_state"):
            s = getattr(self, name)
            if s:
                problems += [f"{name}: {p}" for p in validate_state(s)]
        if self.start_state and self.end_state and not problems:
            got = Cube(self.start_state).apply(self.alg).state
            if got != self.end_state:
                problems.append("replaying moves from start_state does not give end_state")
        return problems

    # ---- (de)serialisation --------------------------------------------

    def to_json(self) -> dict[str, Any]:
        return {
            "format": FORMAT,
            "version": VERSION,
            "source": self.source,
            "start_state": self.start_state,
            "end_state": self.end_state,
            "moves": [m.to_json() for m in self.moves],
            "phases": [asdict(p) for p in self.phases],
            "notes": self.notes,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "SolveFile":
        if data.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file")
        if data.get("version", 1) > VERSION:
            raise ValueError(f"unsupported version {data['version']}")
        return cls(
            start_state=data.get("start_state"),
            end_state=data.get("end_state"),
            moves=[Move(**m) for m in data.get("moves", [])],
            source=data.get("source", {}),
            phases=[Phase(**p) for p in data.get("phases", [])],
            notes=data.get("notes", ""),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_json(), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> "SolveFile":
        return cls.from_json(json.loads(Path(path).read_text()))
