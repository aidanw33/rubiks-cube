# Viterbi beam over the last layer with a fixed algorithm vocabulary.
import sys, pickle, time, numpy as np
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.cube import Cube, move_permutation, FACES, invert_alg
from rubiks.algs import BASE_ALGS, conjugate, mirror, _whole_cube_rotations
from rubiks.track import (_segment_obs,_mismatches,_scheme_faces,_face_slots,_obs_faces,
                          _poisson_cost, state_to_ints)
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
first,last,beam,rate=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4])
starts=sys.argv[5].split(',') if not sys.argv[5].endswith('.txt') else open(sys.argv[5]).read().split(',')  # start states
out=sys.argv[6]
DIR=sys.argv[7] if len(sys.argv)>7 else 'F'
import os
ALG_NAMES=os.environ['ALGS'].split(',') if os.environ.get('ALGS') else [n for n in BASE_ALGS if n in ("OLL line","OLL L","Sune","Antisune","H OLL","Pi OLL","Ua perm","Ub perm",
  "T perm","J perm","Y perm","Aa perm","H perm","Z perm","beginner corner perm","sexy","reverse sexy","sledgehammer",
  "hedgeslammer","D corner twist","D corner twist x2","sexy x2")]
UPS=os.environ.get('UPS','Y')
rots=[r for r in _whole_cube_rotations() if Cube().apply(r).state[4] in UPS]  # alg's U face shows yellow
vocab={}
for n in ALG_NAMES:
    a=BASE_ALGS[n]
    for vn,va in ((n,a),(n+" inv"," ".join(invert_alg(a))),(n+" L",mirror(a)),(n+" L inv"," ".join(invert_alg(mirror(a))))):
        for r in rots:
            mv=tuple(conjugate(va,r))
            for auf in ((),('D',),("D'",),('D2',)):
                seq=auf+mv
                vocab.setdefault(seq,(vn+(' +'+auf[0] if auf else '')))
if os.environ.get('SINGLES'):
    for f in 'UDLRFB':
        for x in ('',"'",'2'): vocab.setdefault((f+x,),'turn')
vocab.setdefault(('D',),'AUF'); vocab.setdefault(("D'",),'AUF'); vocab.setdefault(('D2',),'AUF')
SEQS=list(vocab); NAMES=[vocab[s] for s in SEQS]
if DIR=='B': SEQS=[tuple(invert_alg(list(s))) for s in SEQS]
L=np.array([len(s) for s in SEQS])
print('vocab',len(SEQS),flush=True)
MP={m:move_permutation(m) for m in {m for s in SEQS for m in s}}
# prefix perms: PREF[i][p] applies first p moves: state_after = state[PREF[i][p]]
PREF=[]
for s in SEQS:
    p=np.arange(54); lst=[p]
    for m in s: p=p[MP[m]]; lst.append(p)
    PREF.append(np.array(lst))
# flat table of (alg, prefix length>=1)
FA=np.concatenate([[i]*L[i] for i in range(len(SEQS))]); FP=np.concatenate([np.arange(1,L[i]+1) for i in range(len(SEQS))])
FPERM=np.stack([PREF[i][p] for i,p in zip(FA,FP)])
ALG_COST=np.log(len(SEQS)/4)
st=Cube().state
face_of=_scheme_faces({f: st[FACES.index(f)*9+4] for f in FACES})
INT='WYGBRO'
# hyp: (cost, base_state, alg or -1, pos, path)
hyps=[(0.0, state_to_ints(s), -1, 0, []) for s in starts]
t_ref=segs[first].t0 if DIR=='F' else segs[last].t1
ANCH={}
for a in filter(None,os.environ.get('ANCHOR','').split(';')):
    k,f,p=a.split(':'); ANCH[int(k)]=(f,p)
from rubiks.track import rotated_slots, COLOR_TO_INT
hist={}
T=time.time()
for si in (range(first,last+1) if DIR=='F' else range(last,first-1,-1)):
    seg=segs[si]; obs=_segment_obs(seg,face_of)
    if not obs: continue
    gap=max((seg.t0-t_ref) if DIR=='F' else (t_ref-seg.t1),1/30); lam=rate*gap; nmax=int(3+rate*3*gap)
    S=[];C=[];META=[]
    for hi,(c,base,a,p,path) in enumerate(hyps):
        if a>=0:
            qs=np.arange(p,min(L[a],p+nmax)+1)
            S.append(base[PREF[a][qs]]); C.append(c+_poisson_cost(qs-p,lam)); META+= [(hi,a,q,0) for q in qs]
            if L[a]-p>nmax: continue
            done=L[a]-p; cur=base[PREF[a][L[a]]]
        else:
            done=0; cur=base
            S.append(cur[None]); C.append(np.array([c+_poisson_cost(np.array([0]),lam)[0]])); META.append((hi,-1,0,0))
        ok=FP+done<=nmax
        S.append(cur[FPERM[ok]]); C.append(c+ALG_COST+_poisson_cost(FP[ok]+done,lam)); META+= [(hi,int(i),int(q),1) for i,q in zip(FA[ok],FP[ok])]
    S=np.concatenate(S); C=np.concatenate(C)
    faces=_obs_faces(obs)
    fs={f:S[:,_face_slots(f).ravel()] for f in faces}
    good,nats,nbad=_mismatches(fs,obs,2)
    tot=C+nats
    if si in ANCH:
        face,pat=ANCH[si]; okm=np.zeros(len(S),bool)
        for r in range(4):
            sl=rotated_slots(face,r); sub=S[:,sl]
            for p in (pat,pat[::-1]):
                okm|=(sub==np.array([COLOR_TO_INT[c] for c in p])).all(axis=1)
        tot=tot+np.where(okm,0,30.0); print('anchor matches',okm.sum(),flush=True)
    order=np.argsort(tot)
    new=[];seen=set()
    for k in order:
        hi,a,q,isnew=META[k]
        key=(S[k].tobytes(), a if (a>=0 and q<L[a]) else -1, q if (a>=0 and q<L[a]) else 0)
        if key in seen: continue
        seen.add(key)
        c,base,a0,p0,path=hyps[hi]
        if isnew:
            nb = base[PREF[a0][L[a0]]] if a0>=0 else base
            npath=path+[(si,a)]
        else:
            nb=base; npath=path
        if a>=0 and q==L[a]:
            nb=nb[PREF[a][q]]; a2,q2=-1,0
        else: a2,q2=a,q
        new.append((float(tot[k]),nb,a2,q2,npath))
        if len(new)>=beam: break
    hyps=new; t_ref=seg.t0 if DIR=='F' else seg.t1; hist[si]=[(h[0],(h[1][PREF[h[2]][h[3]]] if h[2]>=0 else h[1]).copy(),h[2],h[3],h[4]) for h in hyps]
    b=hyps[0]
    print(si, seg, 'n',len(S),'cost',round(b[0],1),'algs',[NAMES[x[1]] for x in b[4]][-4:], 'in',(NAMES[b[2]],b[3]) if b[2]>=0 else '-', flush=True)
def cur_state(h):
    c,base,a,p,path=h
    return base[PREF[a][p]] if a>=0 else base
solved=state_to_ints(Cube().state) if DIR=='F' else state_to_ints(sys.argv[8])
fin=[h for h in hyps if (cur_state(h)==solved).all()]
print('solved hyps',len(fin), 'best', round(fin[0][0],1) if fin else None, 'overall best',round(hyps[0][0],1))
pickle.dump({'hist':hist,'final':hyps[:200],'SEQS':SEQS,'NAMES':NAMES},open(out,'wb'))
if fin:
    print([(x[0],round(segs[x[0]].t0,2),NAMES[x[1]],' '.join(SEQS[x[1]])) for x in fin[0][4]])
print(time.time()-T,'s')
