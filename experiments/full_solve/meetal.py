import pickle,sys
F=pickle.load(open(sys.argv[1],'rb'))['hist']; B=pickle.load(open(sys.argv[2],'rb'))['hist']
res=[]
for si in sorted(set(F)&set(B)):
    bm={}
    for h in B[si]: bm.setdefault(h[1].tobytes(),h)
    for r,h in enumerate(F[si]):
        y=bm.get(h[1].tobytes())
        if y is not None: res.append((round(h[0]+y[0],1),si,r)); break
print(sorted(res)[:10], len(res))
