import pickle,sys,numpy as np
sys.path.insert(0,'/home/user/rubiks-cube')
from rubiks.track import rotated_slots, COLOR_TO_INT
from rubiks.cube import FACES
_,s=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
H=pickle.load(open(sys.argv[1],'rb'))
FO={'W':'U','R':'R','G':'F','Y':'D','O':'L','B':'B'}
segl=[int(x) for x in sys.argv[2].split(',')]
for i in segl:
    if i not in H: print(i,'missing'); continue
    st=H[i][0][0]; out=[]
    for col,fo in s[i].faces.items():
        cells=[k for k in range(9) if fo.known[k] and fo.colors[k]!='?']
        if len(cells)<6: continue
        best=min(sum(int(st[rotated_slots(FO[col],r)[k]])!=COLOR_TO_INT[fo.colors[k]] for k in cells) for r in range(4))
        out.append(f"{col}:{best}/{len(cells)}")
    print(i, round(s[i].t0,2), out)
