"""Build a solve file from a forward path (scramble -> meet segment) and a
backward path (meet segment -> solved)."""
import sys, pickle, json
sys.path.insert(0, '/home/user/rubiks-cube')
from rubiks.cube import Cube
from rubiks.solvefile import SolveFile, Move

INT = "WYGBRO"


def explained(segs, lo, hi, skipped):
    sk = set(skipped)
    return [i for i in range(lo, hi + 1) if segs[i].faces and i not in sk]


def windows_forward(segs, steps, first, meet, skipped):
    ex = explained(segs, first, meet, skipped)
    out = []
    for si, lab, mv in steps:
        prev = [j for j in ex if j < si]
        t_a = segs[prev[-1]].t1 if prev else segs[first].t0
        out.append((t_a, segs[si].t0, si, lab, mv, len([j for j in range(prev[-1] + 1 if prev else first, si) if segs[j].faces])))
    return out


def windows_backward(segs, steps, meet, last, skipped):
    ex = explained(segs, meet, last, skipped)
    out = []
    for si, lab, mv in steps:
        nxt = [j for j in ex if j > si]
        t_b = segs[nxt[0]].t0 if nxt else segs[last].t1
        out.append((segs[si].t1, t_b, si, lab, mv, len([j for j in range(si + 1, nxt[0] if nxt else last + 1) if segs[j].faces])))
    return out


def confidence(n_moves, n_skipped_between, is_macro):
    c = 0.95
    if n_moves >= 3:
        c -= 0.15
    if n_moves >= 5:
        c -= 0.15
    if n_skipped_between:
        c -= 0.2
    if is_macro:
        c += 0.05  # a known algorithm is likelier than the same count of free turns
    return round(max(0.3, min(0.95, c)), 2)


def build(segs, start_state, f_steps, f_skipped, b_steps, b_skipped, first, meet, last, fps, nframes, video):
    moves = []
    for side, wins in (("forward", windows_forward(segs, f_steps, first, meet, f_skipped)),
                       ("backward", windows_backward(segs, b_steps, meet, last, b_skipped))):
        for t_a, t_b, si, lab, mv, nskip in wins:
            n = len(mv)
            is_macro = bool(lab) and lab != " ".join(mv)
            conf = confidence(n, nskip, is_macro)
            for k, m in enumerate(mv):
                t = t_a + (t_b - t_a) * (k + 1) / (n + 1)
                moves.append(Move(m, round(t, 3), int(round(t * fps)), conf, f"search-{side}" + (f" ({lab})" if is_macro else "")))
    sf = SolveFile(start_state=start_state, moves=moves,
                   source={"video": video, "fps": fps, "frames": nframes})
    sf.end_state = Cube(start_state).apply(" ".join(m.move for m in moves)).state
    return sf


if __name__ == "__main__":
    model, segs = pickle.load(open('/tmp/proto/segs3.pkl', 'rb'))
    tot, meet, fx, bx = pickle.load(open(sys.argv[1], 'rb'))
    from rubiks.scramble import reconstruct_start
    s0, _ = reconstruct_start(segs, 9.6)
    sf = build(segs, s0, fx[2], fx[4], bx[2], bx[4], 32, meet, len(segs) - 1, 29.97, 4044, "Untitled.mov")
    print(len(sf.moves), sf.end_state == Cube().state)
    sf.save(sys.argv[2])
