import sys,pickle,numpy as np
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.cube import move_permutation, invert_alg
from rubiks.track import rotated_slots, COLOR_TO_INT
F=pickle.load(open(sys.argv[1],'rb'))['hist']; B=pickle.load(open(sys.argv[2],'rb'))['hist']
kf,kb,N,D=int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6])
MOVES=[f+s for f in 'UDLRFB' for s in ('',"'",'2')]
P=np.stack([move_permutation(m) for m in MOVES])
def expand(states,depth):
    # returns array of states and (origin idx, move seq) lists
    cur=states; org=np.arange(len(states)); seqs=[()]*len(states)
    allS=[cur]; allO=[org]; allQ=[seqs]
    for d in range(depth):
        ns=cur[:,P].reshape(-1,54)  # cur[i][P[m]]
        no=np.repeat(org,len(MOVES)); nq=[q+(m,) for q in seqs for m in MOVES]
        cur,org,seqs=ns,no,nq
        allS.append(cur); allO.append(org); allQ.append(seqs)
    return np.concatenate(allS),np.concatenate(allO),[q for Q in allQ for q in Q]
fs=np.stack([h[1] for h in F[kf][:N]]); bs=np.stack([h[1] for h in B[kb][:N]])
FS,FO,FQ=expand(fs,D); print('forward',len(FS),flush=True)
BS,BO,BQ=expand(bs,D); print('backward',len(BS),flush=True)
idx={}
for i in range(len(BS)): idx.setdefault(BS[i].tobytes(),i)
hits=[]
for i in range(len(FS)):
    j=idx.get(FS[i].tobytes())
    if j is not None:
        n=len(FQ[i])+len(BQ[j])
        hits.append((n, F[kf][FO[i]][0]+B[kb][BO[j]][0], int(FO[i]), int(BO[j]), FQ[i], BQ[j]))
hits.sort(key=lambda h:(h[0],h[1]))
print('hits',len(hits)); 
for h in hits[:10]: print(h[0],round(h[1],1),h[2],h[3],h[4],'| back',h[5])
pickle.dump(hits[:50],open('/tmp/proto/mitm_hits.pkl','wb'))
