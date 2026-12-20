import sys,pickle,numpy as np,itertools
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.cube import Cube, FACES, CORNERS, EDGES, is_solvable
from rubiks.track import rotated_slots
def linear_sum_assignment(cost):
    n=len(cost); best=None
    for p in itertools.permutations(range(n)):
        v=sum(cost[i,p[i]] for i in range(n))
        if best is None or v<best[0]: best=(v,p)
    return np.arange(n),np.array(best[1])
_,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
FO={'W':'U','R':'R','G':'F','Y':'D','O':'L','B':'B'}
SOL=Cube().state
lo,hi=int(sys.argv[1]),int(sys.argv[2])
reads=[]
for si in range(lo,hi+1):
    for col,fo in segs[si].faces.items():
        cells=[k for k in range(9) if fo.known[k] and fo.colors[k]!='?' and k!=4]
        if len(cells)<5: continue
        reads.append((si,col,fo,cells))
def votes_for(drot):
    V=np.zeros((54,6))
    for si,col,fo,cells in reads:
        f=FO[col]
        if f=='D': rs=[drot]
        elif f=='U': continue
        else:
            sc=[]
            for r in range(4):
                sl=rotated_slots(f,r)
                top=[k for k in cells if sl[k]-FACES.index(f)*9<3]
                sc.append(sum(fo.colors[k]==col for k in top)-0.01*len([k for k in top if fo.colors[k]!=col]))
            rs=[int(np.argmax(sc))]
        sl=rotated_slots(f,rs[0])
        for k in cells: V[sl[k],'WYGBRO'.index(fo.colors[k])]+=1
    return V
best=None
SC=Cube().state
cols='WYGBRO'
for drot in range(4):
    V=votes_for(drot)
    # pieces: first layer fixed solved; others assigned
    def solve(pieces):
        fixed=[p for p in pieces if any(q<9 for q in p)]
        free=[p for p in pieces if not any(q<9 for q in p)]
        n=len(free); cost=np.zeros((n,n)); ori=np.zeros((n,n),int)
        for i,pc in enumerate(free):   # piece identity by its solved colors
            pcol=[SC[q] for q in pc]
            for j,sl in enumerate(free):
                bestv=-1;bo=0
                for o in range(len(sl)):
                    v=sum(V[sl[(k+o)%len(sl)],cols.index(pcol[k])] for k in range(len(sl)))
                    if v>bestv: bestv=v;bo=o
                cost[i,j]=-bestv; ori[i,j]=bo
        r,c=linear_sum_assignment(cost)
        return free,r,c,ori,-cost[r,c].sum()
    fc,rc,cc,oc,vc=solve(CORNERS); fe,re,ce,oe,ve=solve(EDGES)
    st=list(SC)
    for pieces,(free,r,c,ori) in ((CORNERS,(fc,rc,cc,oc)),(EDGES,(fe,re,ce,oe))):
        for i,j in zip(r,c):
            pc=free[i]; sl=free[j]; o=ori[i,j]
            for k in range(len(sl)): st[sl[(k+o)%len(sl)]]=SC[pc[k]]
    st=''.join(st)
    tot=vc+ve
    print('drot',drot,'votes',round(tot,1),'of',round(V.sum(),1),'solvable',is_solvable(st), st)
    if best is None or tot>best[0]: best=(tot,st)
open('/tmp/proto/sstar.txt','w').write(best[1])
