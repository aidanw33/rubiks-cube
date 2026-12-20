# Full-solve reconstruction experiments (Untitled.mov)

Scratch scripts used to build the full-solve solve file. They read pickles in
/tmp/proto (segments from the vision pass, search histories), so they are a
record of the method, not a ready-to-run tool.

- `run3.py`, `run_from.py`, `run_mid.py`, `run_ll.py`: beam searches (rubiks.track.beam_search) forward from the scramble, backward from a known state, or from a saved beam.
- `llgen.py`, `llscore.py`: enumerate the 62,208 last-layer states (first two layers solved) and score them against readings around 113s.
- `llalign.py`: Viterbi beam over a fixed algorithm vocabulary (prefixes of known algorithms, AUFs, optional single turns), forward or backward, with optional eye-read face anchors (ANCHOR=seg:face:9 colors). This is what tracked the last layer: the solver uses beginner-method corner swaps and R' D' R D twists.
- `edges.py`, `sstar.py`, `mitm.py`: attempts to close the 72-75s gap (edge-insert enumeration, state from readings, meet in the middle).
- `v2.py`, `v3.py`: assemble the solve file from the pieces; `bridge.py` connects two states with the two-phase solver (marked untracked, confidence 0).
