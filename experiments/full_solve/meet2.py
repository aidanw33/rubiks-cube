import pickle,sys
F=pickle.load(open(sys.argv[1],'rb')); B=pickle.load(open(sys.argv[2],'rb'))
common=sorted(set(F)&set(B)); best=None; hits=[]
for k in common:
    bm={x[0].tobytes():x for x in B[k]}
    for r,x in enumerate(F[k]):
        y=bm.get(x[0].tobytes())
        if y is not None:
            hits.append((k,r,round(x[1]+y[1],1)))
            if best is None or x[1]+y[1]<best[0]: best=(x[1]+y[1],k,x,y)
print('common segs',len(common), 'range', (common[0],common[-1]) if common else None, 'hits',len(hits), sorted(hits,key=lambda h:h[2])[:10])
if best: pickle.dump(best,open(sys.argv[3],'wb')); print('best meet seg',best[1],'cost',round(best[0],1))
