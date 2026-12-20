import sys,pickle,numpy as np,itertools
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.cube import Cube, move_permutation, invert_alg, FACES
from rubiks.algs import BASE_ALGS, conjugate, mirror, _whole_cube_rotations
from rubiks.track import state_to_ints, _segment_obs,_mismatches,_scheme_faces,_face_slots,_obs_faces
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
M=pickle.load(open('/tmp/proto/hM1.pkl','rb'))
end=M[int(sys.argv[1])][0][0]
rots=[r for r in _whole_cube_rotations() if Cube().apply(r).state[4]=='Y']
algs={}
a=BASE_ALGS["beginner F2L edge"]
for v in (a,mirror(a)):
    for r in rots: algs[tuple(conjugate(v,r))]=1
algs=list(algs); print('edge algs',len(algs))
def perm(seq):
    p=np.arange(54)
    for m in seq: p=p[move_permutation(m)]
    return p
# backward: state_before = state_after[inverse perm]
units=[]
for auf in ((),('D',),("D'",),('D2',)):
    for al in algs:
        seq=auf+al; p=perm(seq); units.append((seq,np.argsort(p)))
st=Cube().state
face_of=_scheme_faces({f: st[FACES.index(f)*9+4] for f in FACES})
def first_layer(x):
    s=x.reshape(-1,54) if x.ndim==1 else x
    ok=(s[:,0:9]==0).all(1)
    for f in 'RFLB':
        i=FACES.index(f)*9; ok&=(s[:,i:i+3]==s[:,i+4:i+5]).all(1)
    return ok
print('end first layer', first_layer(end))
cands={end.tobytes():(end,[])}
level=[(end,[])]
for depth in range(1,int(sys.argv[2])+1):
    nl=[]
    for x,path in level:
        for seq,ip in units:
            y=x[ip]
            k=y.tobytes()
            if k not in cands: cands[k]=(y,[seq]+path); nl.append((y,[seq]+path))
    level=nl; print('depth',depth,len(cands),flush=True)
S=np.stack([v[0] for v in cands.values()]); P=[v[1] for v in cands.values()]
print('all first layer', first_layer(S).all())
for si in [int(x) for x in sys.argv[3].split(',')]:
    obs=_segment_obs(segs[si],face_of); faces=_obs_faces(obs)
    g,nats,nb=_mismatches({f:S[:,_face_slots(f).ravel()] for f in faces},obs,2)
    o=np.argsort(nats)
    print(si,segs[si],'best',[(round(float(nats[i]),1),len(P[i])) for i in o[:8]],'garbage',round(sum(r.garbage for r in obs),1))
    if si==int(sys.argv[3].split(',')[-1]):
        pickle.dump([(S[i],P[i],float(nats[i])) for i in o[:200]],open('/tmp/proto/edgecands.pkl','wb'))
