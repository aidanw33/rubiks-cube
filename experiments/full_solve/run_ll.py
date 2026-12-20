import sys,pickle,time,numpy as np
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.track import beam_search
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
A=np.load('/tmp/proto/ll.npy'); o,c=np.load('/tmp/proto/llrank.npy')
N,beam,first,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),sys.argv[4]
INT='WYGBRO'
starts=[(''.join(INT[x] for x in A[int(i)]), float(cc-c[0])) for i,cc in zip(o[:N],c[:N])]
hist={}
def cb(si,hs): hist[si]=hs
t=time.time()
beam_search(segs,starts,forward=True,first=first,last=len(segs)-1,beam=beam,slack=10,progress=True,on_segment=cb,macro_pairs=False)
pickle.dump({si:[(h.state,h.cost,h.steps,h.misreads,h.skipped) for h in hs] for si,hs in hist.items()},open(out,'wb'))
last=hist[max(hist)]
for r,h in enumerate(last[:100]):
    if (h.state.reshape(6,9)==h.state.reshape(6,9)[:,4:5]).all(): print('SOLVED at rank',r,'cost',round(h.cost,1),'moves',len(h.moves),'mis',h.misreads); break
else: print('no solved state in final beam')
print(time.time()-t,'s')
