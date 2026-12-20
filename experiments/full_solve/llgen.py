import sys, numpy as np, pickle
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.cube import Cube, move_permutation
from rubiks.track import state_to_ints
def perm(alg):
    p=np.arange(54)
    for t in alg.split():
        p=p[move_permutation(t)]
    return p
# check composition convention against Cube
c=Cube().apply("L D L' D L D2 L'"); s=state_to_ints(Cube().state)
gens=["D","L D L' D L D2 L'","F L D L' D' F'","L D L' D' L' F L2 D' L' D' L D L' F'"]
P=[perm(g) for g in gens]
for g,p in zip(gens,P):
    assert ''.join("WYGBRO"[x] for x in s[p])==Cube().apply(g).state, g
for g,p in zip(gens,P):
    y=s[p]; assert (y[:9]==0).all() and (y[18+3:18+6]==s[18+3:18+6]).all(), g
# BFS
start=s.tobytes(); seen={start}; frontier=[s]
while frontier:
    nf=[]
    for x in frontier:
        for p in P:
            y=x[p]
            for _ in range(3):
                k=y.tobytes()
                if k not in seen: seen.add(k); nf.append(y)
                y=y[p]
    frontier=nf
    assert len(seen)<70000
print(len(seen))
A=np.array([np.frombuffer(k,dtype=s.dtype) for k in seen])
# check F2L intact
print((A[:,:9]==0).all(), A.shape)
np.save('/tmp/proto/ll.npy',A)
