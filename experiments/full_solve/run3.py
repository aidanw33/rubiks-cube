import sys,pickle,time,os
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.track import beam_search
from rubiks.scramble import reconstruct_start
from rubiks.cube import Cube
model,segs=pickle.load(open(os.environ.get('SEGS','/tmp/proto/segs3.pkl'),'rb'))
d,beam,slack,first,last,out=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]),sys.argv[6]
hist={}
def save():
    pickle.dump({si:[(h.state,h.cost,h.steps,h.misreads,h.skipped) for h in hs] for si,hs in hist.items()},open(out,'wb'))
def cb(si,hs):
    hist[si]=hs
    if len(hist)%10==0: save()
t=time.time()
start=reconstruct_start(segs,9.6)[0] if d=='F' else Cube().state
beam_search(segs,start,forward=(d=='F'),first=first,last=last,beam=beam,slack=slack,progress=True,on_segment=cb,macro_pairs=os.environ.get("PAIRS","1")=="1")
save(); print(time.time()-t,'s',flush=True)
