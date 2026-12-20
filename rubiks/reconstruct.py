"""Video in, solve file out: the whole reconstruction, with no manual steps.

1. Read every frame (parallel, cached) and calibrate colors on this video.
2. Group frames into segments of steady readings.
3. Read the scramble from the inspection views.
4. If the video ends solved, find the moment the first two layers are done
   and the last-layer case then (:mod:`rubiks.lastlayer`), track the last
   layer forward from it with known algorithms (:mod:`rubiks.vocab`), and
   track the first two layers from both ends: forward from the scramble and
   backward from the F2L-done state (:func:`rubiks.track.beam_search`).
5. Join the two tracks where they meet, or, where neither could follow the
   cube, connect them with a computed shortest path that the solve file marks
   as untracked (confidence 0).
"""

from __future__ import annotations

import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .bridge import bridge
from .cube import Cube
from .frames import cached_frames, calibrate_colors
from .lastlayer import find_f2l_done
from .observe import build_segments
from .scramble import reconstruct_start
from .solvefile import Move, Phase, SolveFile
from .track import beam_search
from .vocab import BEGINNER_LL, CFOP_LL, align, build_vocab

LETTERS = "WYGBRO"
SOLVED = Cube().state


def _s(a) -> str:
    return "".join(LETTERS[c] for c in a)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------------------------------------------------------------- start / end

def find_start(segments, t_max: float = 30.0):
    """The scramble, read from the inspection views. Tries several lengths of
    inspection and keeps the state most of them agree on."""
    votes: Counter = Counter()
    score_of = {}
    t_last = segments[-1].t1
    for t in np.arange(3.0, min(t_max, t_last / 3) + 0.01, 1.0):
        state, score = reconstruct_start(segments, float(t))
        if state:
            votes[state] += 1
            score_of[state] = max(score, score_of.get(state, 0))
    if not votes:
        return None
    return max(votes, key=lambda s: (votes[s], score_of[s]))


def ends_solved(segments, seconds: float = 2.0) -> bool:
    """True when the readings of the last few seconds look like a solved cube:
    faces of one color, or (a grid that straddles an edge) rows or columns
    that are each one color, mostly the centre's."""
    t_end = segments[-1].t1
    good, bad, colors = 0, 0, set()
    for seg in segments:
        if seg.t1 < t_end - seconds:
            continue
        for c, fo in seg.faces.items():
            cells = [i for i in range(9) if fo.known[i] and fo.colors[i] != "?"]
            if len(cells) < 6:
                continue
            col = {i: fo.colors[i] for i in cells}
            rows_ok = all(len({col[i] for i in cells if i // 3 == r}) <= 1 for r in range(3))
            cols_ok = all(len({col[i] for i in cells if i % 3 == k}) <= 1 for k in range(3))
            mostly = sum(v == c for v in col.values()) >= len(cells) / 2
            if (rows_ok or cols_ok) and mostly:
                good += seg.n_frames
                colors.add(c)
            else:
                bad += seg.n_frames
    return len(colors) >= 2 and good >= 0.7 * (good + bad)


# ------------------------------------------------------------- track health

def healthy_until(points, min_span: float = 8.0) -> int:
    """Index into points [(segment, elapsed seconds, misreads)] of the last
    point before the track lost the cube. A lost track keeps guessing wrong,
    so its misread count climbs much faster: fit two straight lines to
    misreads over time and take the break where the slope jumps (to at least
    twice the earlier slope and by at least one misread a second)."""
    if len(points) < 6:
        return len(points) - 1
    ts = np.array([p[1] for p in points], float)
    ms = np.array([p[2] for p in points], float)
    best, best_err = None, None
    for k in range(3, len(points) - 3):
        if ts[k] < min_span or ts[-1] - ts[k] < min_span:
            continue
        err, slopes = 0.0, []
        for lo, hi in ((0, k + 1), (k, len(points))):
            t, m = ts[lo:hi], ms[lo:hi]
            A = np.vstack([t, np.ones_like(t)]).T
            coef, *_ = np.linalg.lstsq(A, m, rcond=None)
            err += float(((A @ coef - m) ** 2).sum())
            slopes.append(coef[0])
        if slopes[1] >= max(2 * slopes[0], slopes[0] + 1.0) and (best_err is None or err < best_err):
            best, best_err = k, err
    return len(points) - 1 if best is None else best


def _run_beam(args):
    segments, starts, forward, first, last, beam, stop_after = args
    t0 = segments[first].t0 if forward else segments[last].t1
    points = []
    hist = {}

    def on_segment(si, hyps):
        hist[si] = hyps
        el = (segments[si].t0 - t0) if forward else (t0 - segments[si].t1)
        points.append((si, el, hyps[0].misreads))
        if len(points) % 10 == 0:
            log(f"{'forward' if forward else 'backward'} track at {segments[si].t0:.1f}s, "
                f"{len(hyps[0].moves)} moves")
        if stop_after is None or len(points) < 20 or len(points) % 5:
            return False
        h = healthy_until(points)
        return h < len(points) - 1 and el - points[h][1] > stop_after

    beam_search(segments, starts, forward=forward, first=first, last=last, beam=beam,
                slack=10, on_segment=on_segment, macro_pairs=False)
    return hist, points


# -------------------------------------------------------------- assembly

def _confidence(n_moves: int, is_macro: bool) -> float:
    c = 0.95 - (0.15 if n_moves >= 3 else 0) - (0.15 if n_moves >= 5 else 0)
    return round(min(0.95, c + (0.05 if is_macro else 0)), 2)


@dataclass
class _Builder:
    segments: list
    fps: float
    start: str

    def __post_init__(self):
        self.moves: list[Move] = []
        self.phases: list[Phase] = []

    def state(self) -> str:
        return Cube(self.start).apply(" ".join(m.move for m in self.moves)).state

    def spread(self, mv, t_a, t_b, conf, source):
        if t_b <= t_a:
            t_b = t_a + 0.3 * max(len(mv), 1)
        for k, m in enumerate(mv):
            t = t_a + (t_b - t_a) * (k + 1) / (len(mv) + 1)
            self.moves.append(Move(m, round(t, 3), int(round(t * self.fps)), conf, source))

    def phase(self, name, n0):
        if len(self.moves) > n0:
            self.phases.append(Phase(name, n0, len(self.moves) - 1))

    def beam_steps(self, steps, forward, source):
        """Steps of a beam-search hypothesis: moves happen in the gap before
        (forward) or after (backward) the segment they are attached to."""
        S = self.segments
        for si, lab, mv in steps:
            if forward:
                t_a, t_b = (S[si - 1].t1 if si > 0 else S[si].t0), S[si].t0
            else:
                t_a, t_b = S[si].t1, (S[si + 1].t0 if si + 1 < len(S) else S[si].t1)
            is_macro = bool(lab) and lab != " ".join(mv)
            self.spread(list(mv), t_a, t_b, _confidence(len(mv), is_macro),
                        source + (f": {lab}" if is_macro else ""))

    def vocab_steps(self, steps, forward, conf, source):
        S = self.segments
        for i, (si, name, mv) in enumerate(steps):
            if forward:
                t_a = S[si - 1].t1 if si > 0 else S[si].t0
                t_b = S[steps[i + 1][0] - 1].t1 if i + 1 < len(steps) else S[si].t1
            else:
                t_a = S[si].t1
                t_b = S[steps[i + 1][0]].t1 if i + 1 < len(steps) else S[min(si + 1, len(S) - 1)].t0
            self.spread(mv, t_a, t_b, conf, f"{source}: {name}")


def _simplify_tail(moves: list[str], start: str) -> list[str]:
    """Cut a tail that nets out to one face turn (the search sometimes explains
    a last regrip with turns that cancel)."""
    st = Cube(start)
    states = [st.state]
    for m in moves:
        st = Cube(st.state).apply(m)
        states.append(st.state)
    end = states[-1]
    for j in range(len(moves) - 1):
        for f in "UDLRFB":
            for x in ("", "'", "2"):
                if Cube(states[j]).apply(f + x).state == end:
                    return moves[:j] + [f + x]
    return moves


# -------------------------------------------------------------- main entry

def reconstruct(video: str | Path, out_dir: str | Path, workers: int = 4, beam: int = 100,
                ll_beam: int = 500) -> SolveFile:
    video, out_dir = Path(video), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"reading {video.name}")
    records, fps = cached_frames(video, out_dir / "frames.pkl", workers=workers, progress=log)
    model = calibrate_colors(records)
    segments = build_segments(records, model)
    log(f"{len(segments)} steady segments over {segments[-1].t1:.1f}s")

    start = find_start(segments)
    if start is None:
        raise RuntimeError("could not read all six faces during inspection; show every face "
                           "to the camera before the first turn")
    log(f"scramble: {start}")
    solved_end = ends_solved(segments)
    log("video ends solved" if solved_end else "video does not end solved: tracking forward only")
    last = len(segments) - 1
    b = _Builder(segments, fps, start)
    notes = ["Reconstructed automatically from video. States use a fixed frame (white up, green "
             "front); whole-cube rotations are not recorded."]

    anchor = find_f2l_done(segments, len(segments) // 3, last, progress=log) if solved_end else None
    ll = None
    if anchor:
        log(f"first two layers done by {anchor.t:.1f}s")
        best = None
        for name, algs in (("beginner", BEGINNER_LL), ("CFOP", CFOP_LL), ("mixed", BEGINNER_LL + CFOP_LL)):
            vocab = build_vocab(tuple(dict.fromkeys(algs)))
            res = align(segments, anchor.states, anchor.segment, last, vocab, beam=ll_beam)
            fin = [h for h in res.final if _s(h.state(res.prefixes)) == SOLVED]
            log(f"last layer with {name} algorithms: "
                + (f"reaches solved, cost {fin[0].cost:.1f}" if fin else "does not reach solved"))
            if fin and (best is None or fin[0].cost < best[1].cost):
                best = (res, fin[0])
        if best:
            ll = best
        else:
            log("last layer could not be tracked with known algorithms; tracking it like the rest")
            anchor = None

    # Tracks over the first two layers (or the whole solve without an anchor).
    if anchor:
        mid_last = anchor.segment - 1
        back_starts = anchor.states
    else:
        mid_last = last
        back_starts = [(SOLVED, 0.0)] if solved_end else None
    jobs = [(segments, [(start, 0.0)], True, 0, mid_last, beam, 25.0)]
    if back_starts:
        jobs.append((segments, back_starts, False, 0, mid_last, beam, 25.0))
    log("tracking: " + ("forward from the scramble and backward from the known state"
                        if back_starts else "forward from the scramble"))
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        results = list(pool.map(_run_beam, jobs))
    F, fpoints = results[0]
    fk = fpoints[healthy_until(fpoints)][0]

    if back_starts is None:
        h = F[fk][0]
        b.beam_steps(h.steps, True, "tracked forward")
        b.phase("tracked from scramble", 0)
        notes.append(f"Tracked forward from the scramble to {segments[fk].t1:.1f}s; after that "
                     "the tracker lost the cube, so the file stops there.")
    else:
        B, bpoints = results[1]
        bk = bpoints[healthy_until(bpoints)][0]
        log(f"forward track holds to {segments[fk].t1:.1f}s, backward track back to {segments[bk].t0:.1f}s")
        meet = None
        for si in sorted(set(F) & set(B)):
            bm = {h.state.tobytes(): h for h in B[si]}
            for h in F[si]:
                g = bm.get(h.state.tobytes())
                if g is not None and (meet is None or h.cost + g.cost < meet[0]):
                    meet = (h.cost + g.cost, si, h, g)
        if meet:
            _, si, hf, hb = meet
            log(f"tracks meet at {segments[si].t0:.1f}s")
            b.beam_steps(hf.steps, True, "tracked forward")
            b.phase("tracked from scramble", 0)
            n0 = len(b.moves)
            b.beam_steps(hb.steps, False, "tracked backward")
            b.phase("tracked backward", n0)
            notes.append(f"Tracked forward from the scramble and backward from the end; the two "
                         f"tracks agree at {segments[si].t0:.1f}s.")
        else:
            if fk >= bk:
                cands = sorted({s for s in range(bk, fk + 1) if s in F and s in B})
                pick = cands[:: max(1, len(cands) // 6)] or [fk]
                kf, kb, br = None, None, None
                for s in pick:
                    mv = bridge(_s(F[s][0].state), _s(B[s][0].state))
                    if br is None or len(mv) < len(br):
                        kf, kb, br = s, s, mv
            else:
                kf, kb = fk, bk
                br = bridge(_s(F[kf][0].state), _s(B[kb][0].state))
            hf, hb = F[kf][0], B[kb][0]
            b.beam_steps(hf.steps, True, "tracked forward")
            b.phase("tracked from scramble", 0)
            n0 = len(b.moves)
            b.spread(br, segments[kf].t1 if kf < kb else segments[kf].t0,
                     segments[kb].t0 if kf < kb else segments[kf].t1, 0.0,
                     "bridge: not tracked, shortest path between the two tracked states")
            b.phase("not tracked (bridge)", n0)
            n0 = len(b.moves)
            b.beam_steps(hb.steps, False, "tracked backward")
            b.phase("tracked backward", n0)
            notes.append(f"Tracked forward from the scramble to {segments[kf].t1:.1f}s and backward "
                         f"to {segments[kb].t0:.1f}s. Between them the cube could not be followed: "
                         f"the {len(br)} moves there are a computed shortest path that connects "
                         "the two tracked states, not what was turned (confidence 0).")
        if ll:
            res, h = ll
            ll_start = anchor.states[h.start][0]
            cur = b.state()
            if cur != ll_start:  # the two parts picked different turns of the last layer
                n0 = len(b.moves)
                b.spread(bridge(cur, ll_start), segments[anchor.segment - 1].t1,
                         segments[anchor.segment].t0, 0.5, "turn of the last layer between tracked parts")
                b.phase("last-layer turn", n0)
            steps = res.steps(h)
            flat = [m for _, _, q in steps for m in q]
            simple = _simplify_tail(flat, ll_start)
            n0 = len(b.moves)
            if len(simple) < len(flat):
                keep, used = [], 0
                for si, name, q in steps:
                    if used + len(q) <= len(simple) - 1:
                        keep.append((si, name, q))
                        used += len(q)
                    else:
                        if len(simple) - 1 - used > 0:
                            keep.append((si, name, q[: len(simple) - 1 - used]))
                        break
                b.vocab_steps(keep, True, 0.8, "tracked last layer")
                b.spread(simple[-1:], b.moves[-1].t if b.moves else segments[-1].t0,
                         segments[-1].t0, 0.8, "tracked last layer: final turn")
            else:
                b.vocab_steps(steps, True, 0.8, "tracked last layer")
            b.phase("last layer (known algorithms)", n0)
            notes.append(f"The first two layers were done by {anchor.t:.1f}s; the last layer was "
                         "tracked from there with known algorithms.")
    notes.append("Confidence on tracked moves is a heuristic.")
    end = b.state()
    sf = SolveFile(start_state=start, end_state=end, moves=b.moves, phases=b.phases,
                   source={"video": video.name, "fps": fps, "frames": len(records)},
                   notes=" ".join(notes))
    problems = sf.check()
    if problems:
        log("check: " + "; ".join(problems))
    log(f"{len(b.moves)} moves, ends {'solved' if end == SOLVED else 'unsolved'}")
    return sf
