# v2: forward (F) to kf, bridge, backward middle (M) from kb to 342, AUF, last-layer alignment (AL) to solved.
import pickle,sys,os
sys.path.insert(0,'/tmp/proto'); sys.path.insert(0,'/home/user/rubiks-cube')
from bridge import bridge
from assemble import windows_forward, windows_backward, confidence
from rubiks.cube import Cube
from rubiks.solvefile import SolveFile, Move, Phase
from rubiks.scramble import reconstruct_start
INT="WYGBRO"; FPS=29.97
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
Fh,kf,Mh,kb,ALh,out=sys.argv[1],int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5],sys.argv[6]
FIRST=int(os.environ.get('FIRST','28')); MLAST=int(os.environ.get('MLAST','342'))
F=pickle.load(open(Fh,'rb')); M=pickle.load(open(Mh,'rb')); AL=pickle.load(open(ALh,'rb'))
fx=F[kf][0]; mx=M[kb][0]
s=lambda a:''.join(INT[c] for c in a)
s0=reconstruct_start(segs,9.6)[0]
assert Cube(s0).apply(' '.join(m for _,_,mv in fx[2] for m in mv)).state==s(fx[0])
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
add(windows_forward(segs,fx[2],FIRST,kf,fx[4]),'forward'); n1=len(moves)
fs=s(fx[0]); ms=s(mx[0])
br=bridge(fs,ms,22,5.0) if fs!=ms else []
spread(br,segs[kf].t1,segs[kb].t0,0.0,"bridge: not tracked, shortest path between the two tracked states"); n2=len(moves)
add(windows_backward(segs,mx[2],kb,MLAST,mx[4]),'backward from 113s')
cur=Cube(s0).apply(' '.join(m.move for m in moves)).state; n3=len(moves)
# last layer
SEQS,NAMES=AL['SEQS'],AL['NAMES']
sol=Cube().state
fin=[h for h in AL['final'] if s(h[1] if h[2]<0 else h[1])==sol or True]
# rebuild LL moves from the best final hyp that ends solved
best=None
for h in AL['final']:
    c,base,a,p,path=h
    mv=[]; 
    for j,(si,ai) in enumerate(path):
        seq=list(SEQS[ai]) if not (j==len(path)-1 and a==ai and a>=0) else list(SEQS[ai][:p])
        mv.append((si,ai,seq))
    allm=[m for _,_,q in mv for m in q]
    for auf in ([],['D'],["D'"],['D2']):
        if Cube(cur).apply(' '.join(auf+allm)).state==sol:
            best=(h,mv,auf); break
    if best: break
assert best, 'no last-layer path connects'
h,mv,auf=best
spread(auf,segs[MLAST].t1,segs[MLAST+1].t0,0.5,"turn of the last layer between the two tracked parts")
# trim a tail that only nets to one last-layer turn
st=Cube(Cube(s0).apply(' '.join(m.move for m in moves)).state)
flat=[(si,ai,m) for si,ai,q in mv for m in q]
states=[st.state]
for _,_,m in flat: st=Cube(st.state).apply(m); states.append(st.state)
cut=None
for j in range(len(flat)):
    for x in ('D',"D'",'D2'):
        if Cube(states[j]).apply(x).state==sol and len(flat)-j>1: cut=(j,x); break
    if cut: break
times={}
seglist=sorted({si for si,_,_ in mv})
for i,(si,ai,q) in enumerate(mv):
    t_a=segs[si-1].t1 if si-1>=0 else segs[si].t0
    t_b=segs[mv[i+1][0]-1].t1 if i+1<len(mv) else segs[si].t1
    for k,m in enumerate(q): times.setdefault((i,k),t_a+(t_b-t_a)*(k+1)/(len(q)+1))
lab=[]
for i,(si,ai,q) in enumerate(mv):
    for k,m in enumerate(q): lab.append((times[(i,k)],NAMES[ai]))
if cut:
    j,x=cut
    flat=flat[:j]+[(None,None,x)]; tl=lab[:j]+[(lab[-1][0],'AUF')]
else: tl=lab
for (si,ai,m),(t,name) in zip(flat,tl):
    moves.append(Move(m,round(t,3),int(round(t*FPS)),0.8,f"tracked-last-layer: {name}"))
end=Cube(s0).apply(' '.join(m.move for m in moves)).state
print('moves',len(moves),'bridge',len(br),'ends solved',end==sol,'LL moves',len(flat),'cut',cut)
ph=[Phase('tracked from scramble',0,n1-1)]
if n2>n1: ph.append(Phase('not tracked (bridge)',n1,n2-1))
ph.append(Phase('tracked back from 113s (first two layers)',n2,n3-1))
ph.append(Phase('last layer (beginner method)',n3,len(moves)-1))
sf=SolveFile(start_state=s0,end_state=end,moves=moves,phases=ph,
  source={"video":"Untitled.mov","fps":FPS,"frames":4044},
  notes=(f"Reconstructed from video. States use a fixed frame (white up, green front); whole-cube rotations are not recorded. "
         f"Start state read during inspection (0-9.6s). Moves up to {segs[kf].t1:.1f}s tracked forward from the scramble. "
         f"At 113s the first two layers are done and the last layer case was read from the video; moves from {segs[kb].t0:.1f}s to 113s are tracked backward from that state, "
         f"and the last layer (113s to the end) is tracked forward from it with beginner-method algorithms (corner swap, R' D' R D corner twists). "
         + (f"Between {segs[kf].t1:.1f}s and {segs[kb].t0:.1f}s the cube was not tracked: the {len(br)} moves there are a computed shortest path that connects the two tracked states, not what was turned (confidence 0). " if br else "")
         + "Confidence on tracked moves is a heuristic."))
print(sf.check())
sf.save(out)
