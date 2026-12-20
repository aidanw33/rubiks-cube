import sys,pickle,time,numpy as np
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.track import beam_search
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
A=np.load('/tmp/proto/ll.npy'); o,c=np.load('/tmp/proto/llrank.npy')
N,beam,first,last,out=int(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5]
INT='WYGBRO'
starts=[(''.join(INT[x] for x in A[int(i)]), float(cc-c[0])) for i,cc in zip(o[:N],c[:N])]
hist={}
def save(): pickle.dump({si:[(h.state,h.cost,h.steps,h.misreads,h.skipped) for h in hs] for si,hs in hist.items()},open(out,'wb'))
def cb(si,hs):
    hist[si]=hs
    if len(hist)%10==0: save()
t=time.time()
beam_search(segs,starts,forward=False,first=first,last=last,beam=beam,slack=10,progress=True,on_segment=cb,macro_pairs=False)
save(); print(time.time()-t,'s')
