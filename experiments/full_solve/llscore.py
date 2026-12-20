import sys, numpy as np, pickle
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.cube import Cube, move_permutation, FACES
from rubiks.track import _segment_obs,_obs_faces,_mismatches,_scheme_faces,_face_slots,MISREAD_NATS
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
A=np.load('/tmp/proto/ll.npy')
st=Cube().state
face_of=_scheme_faces({f: st[FACES.index(f)*9+4] for f in FACES})
pD=move_permutation('D')
Ak=[A]
for _ in range(3): Ak.append(Ak[-1][:,pD])
lo,hi=int(sys.argv[1]),int(sys.argv[2])
tot=np.zeros(len(A)); totmis=np.zeros(len(A))
for si in range(lo,hi+1):
    obs=_segment_obs(segs[si],face_of)
    if not obs: continue
    faces=_obs_faces(obs)
    best=None
    for B in Ak:
        fs={f:B[:,_face_slots(f).ravel()] for f in faces}
        good,nats,nbad=_mismatches(fs,obs,2)
        best=nats if best is None else np.minimum(best,nats)
    g=sum(r.garbage for r in obs)
    print(si, round(segs[si].t0,2), segs[si], 'garbage',round(g,1),'best',round(best.min(),1), 'n_at_best',(best<=best.min()+1e-6).sum())
    tot+=best
o=np.argsort(tot)
print('top costs',np.round(tot[o[:20]],1))
np.save('/tmp/proto/llrank.npy',np.stack([o,tot[o]]))
INT='WYGBRO'
for i in o[:5]:
    s=''.join(INT[c] for c in A[i]); print([s[j:j+9] for j in range(0,54,9)])
