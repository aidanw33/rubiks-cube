# v3: F9 (scramble->198) + JF anchored forward (198->kf) + bridge + JB anchored backward (kb->251) + M1 (251->342) + LL (AL2)
import pickle,sys
sys.path.insert(0,'/tmp/proto'); sys.path.insert(0,'/home/user/rubiks-cube')
from bridge import bridge
from assemble import windows_forward, windows_backward, confidence
from rubiks.cube import Cube, invert_alg
from rubiks.solvefile import SolveFile, Move, Phase
from rubiks.scramble import reconstruct_start
INT="WYGBRO"; FPS=29.97
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
kf,kb,out=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
F9=pickle.load(open('/tmp/proto/hF9.pkl','rb')); M1=pickle.load(open('/tmp/proto/hM1.pkl','rb'))
JF=pickle.load(open('/tmp/proto/hJF.pkl','rb')); JB=pickle.load(open('/tmp/proto/hJB.pkl','rb')); AL=pickle.load(open('/tmp/proto/hAL2.pkl','rb'))
s=lambda a:''.join(INT[c] for c in a)
s0=reconstruct_start(segs,9.6)[0]
moves=[]
def add(wins,side):
    for t_a,t_b,si,lab,mv,nskip in wins:
        n=len(mv); is_macro=bool(lab) and lab!=" ".join(mv)
        conf=confidence(n,nskip,is_macro)
        for k,m in enumerate(mv):
            t=t_a+(t_b-t_a)*(k+1)/(n+1)
            moves.append(Move(m,round(t,3),int(round(t*FPS)),conf,f"tracked-{side}"+(f": {lab}" if is_macro else "")))
def spread(mv,t_a,t_b,conf,note):
    for k,m in enumerate(mv):
        t=t_a+(t_b-t_a)*(k+1)/(len(mv)+1)
        moves.append(Move(m,round(t,3),int(round(t*FPS)),conf,note))
def cur(): return Cube(s0).apply(' '.join(m.move for m in moves)).state
def al_forward(D,h):
    c,st,a,p,path=h; S=D['SEQS']; res=[]
    for j,(si,ai) in enumerate(path):
        q=list(S[ai])
        if j==len(path)-1 and a>=0 and a==ai: q=q[:p]
        res.append((si,ai,q))
    return res
def al_backward(D,h):
    # forward-time moves from h's state (earlier) to the start (later), as (si, ai, moves) in forward order
    c,st,a,p,path=h; S=D['SEQS']; res=[]
    for j,(si,ai) in enumerate(path):
        q=list(S[ai])
        if j==len(path)-1 and a>=0 and a==ai: q=q[:p]
        res.append((si,ai,invert_alg(q)))
    return res[::-1]
def place(entries,names,forward,conf,note):
    for i,(si,ai,q) in enumerate(entries):
        if forward:
            t_a=segs[si-1].t1; t_b=segs[entries[i+1][0]-1].t1 if i+1<len(entries) else segs[si].t0
        else:
            t_a=segs[si].t1; t_b=segs[entries[i+1][0]].t1 if i+1<len(entries) else segs[si+1].t0
        if t_b<=t_a: t_b=t_a+0.3
        spread(q,t_a,t_b,conf,f"{note}: {names[ai]}")
# 1. F9 to 198, then JF best anchored hyp at kf
jf=JF['hist'][kf][0]
fe=al_forward(JF,jf); fm=[m for _,_,q in fe for m in q]
r=next(r for r,x in enumerate(F9[198][:30]) if Cube(s(x[0])).apply(' '.join(fm)).state==s(jf[1]))
fx=F9[198][r]
add(windows_forward(segs,fx[2],28,198,fx[4]),'forward'); n1=len(moves)
place(fe,JF['NAMES'],True,0.6,"tracked-forward (beginner moves, checked against the white face at 72s)")
assert cur()==s(jf[1]); n2=len(moves)
# 2. JB best anchored hyp at kb, back to M1 at 251
jb=JB['hist'][kb][0]
be=al_backward(JB,jb); bm=[m for _,_,q in be for m in q]
r=next(r for r,x in enumerate(M1[251][:30]) if Cube(s(jb[1])).apply(' '.join(bm)).state==s(x[0]))
mx=M1[251][r]
br=bridge(cur(),s(jb[1]),22,5.0)
spread(br,segs[kf].t1,segs[kb].t0,0.0,"bridge: not tracked, shortest path between the two tracked states"); n3=len(moves)
place(be,JB['NAMES'],False,0.6,"tracked-backward (beginner moves, checked against faces read at 75.6s and 80.3s)")
assert cur()==s(mx[0])
add(windows_backward(segs,mx[2],251,342,mx[4]),'backward from 113s'); n4=len(moves)
# 3. last layer from AL2 (same as v2)
c0=cur(); sol=Cube().state
best=None
for h in AL['final']:
    e=al_forward(AL,h); allm=[m for _,_,q in e for m in q]
    for auf in ([],['D'],["D'"],['D2']):
        if Cube(c0).apply(' '.join(auf+allm)).state==sol: best=(e,auf); break
    if best: break
e,auf=best
spread(auf,segs[342].t1,segs[343].t0,0.5,"turn of the last layer between the two tracked parts")
flat=[(si,ai,m) for si,ai,q in e for m in q]
st=Cube(cur()); states=[st.state]
for _,_,m in flat: st=Cube(st.state).apply(m); states.append(st.state)
cut=next(((j,x) for j in range(len(flat)) for x in ('D',"D'",'D2') if Cube(states[j]).apply(x).state==sol and len(flat)-j>1),None)
if cut:
    j,x=cut; keep=[];cnt=0
    for si,ai,q in e:
        if cnt+len(q)<=j: keep.append((si,ai,q)); cnt+=len(q)
        else: keep.append((si,ai,q[:j-cnt])); break
    e=[k for k in keep if k[2]]
place(e,AL['NAMES'],True,0.8,"tracked-last-layer")
if cut: spread([cut[1]],moves[-1].t,segs[411].t0,0.8,"tracked-last-layer: AUF")
end=cur()
print('moves',len(moves),'bridge',len(br),'ends solved',end==sol, 'gap',round(segs[kf].t1,2),round(segs[kb].t0,2))
ph=[Phase('tracked from scramble',0,n2-1),Phase('not tracked (bridge)',n2,n3-1),
    Phase('tracked back from 113s (first two layers)',n3,n4-1),Phase('last layer (beginner method)',n4,len(moves)-1)]
ph=[p for p in ph if p.end_move>=p.start_move]
sf=SolveFile(start_state=s0,end_state=end,moves=moves,phases=ph,
  source={"video":"Untitled.mov","fps":FPS,"frames":4044},
  notes=(f"Reconstructed from video. States use a fixed frame (white up, green front); whole-cube rotations are not recorded. "
         f"Start state read during inspection (0-9.6s). Moves up to {segs[kf].t1:.1f}s tracked forward from the scramble; from 63s on the search was limited to "
         f"beginner-method moves and checked against the white face read by eye at 72s. At 113s the first two layers are done and the last-layer case was read from the video; "
         f"moves from {segs[kb].t0:.1f}s to 113s are tracked backward from that state (checked against faces read by eye at 75.6s and 80.3s), and the last layer is tracked "
         f"forward with beginner-method algorithms. Between {segs[kf].t1:.1f}s and {segs[kb].t0:.1f}s the cube was not tracked: the {len(br)} moves there are a computed "
         f"shortest path that connects the two tracked states, not what was turned (confidence 0). Confidence on tracked moves is a heuristic."))
print(sf.check()); sf.save(out)
