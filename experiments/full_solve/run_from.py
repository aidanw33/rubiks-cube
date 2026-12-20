# usage: run_from.py HIST SEG DIR BEAM FIRST LAST OUT  -- start from the beam saved at HIST[SEG]
import sys,pickle,time
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.track import beam_search
model,segs=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
H=pickle.load(open(sys.argv[1],'rb')); seg=int(sys.argv[2]); d=sys.argv[3]
beam,first,last,out=int(sys.argv[4]),int(sys.argv[5]),int(sys.argv[6]),sys.argv[7]
INT='WYGBRO'
c0=H[seg][0][1]
starts=[(''.join(INT[v] for v in x[0]), x[1]-c0) for x in H[seg]]
hist={}
def save(): pickle.dump({si:[(h.state,h.cost,h.steps,h.misreads,h.skipped) for h in hs] for si,hs in hist.items()},open(out,'wb'))
def cb(si,hs):
    hist[si]=hs
    if len(hist)%10==0: save()
t=time.time()
beam_search(segs,starts,forward=(d=='F'),first=first,last=last,beam=beam,slack=10,progress=True,on_segment=cb,macro_pairs=False)
save(); print(time.time()-t,'s',flush=True)
