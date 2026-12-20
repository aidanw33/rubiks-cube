import pickle,sys
_,s4=pickle.load(open('/tmp/proto/segs4.pkl','rb'))
INT="WYGBRO"
B=pickle.load(open(sys.argv[1],'rb'))
for si in sorted(B):
    t=s4[si].t0
    if 112.9<t<113.7:
        good=[r for r,x in enumerate(B[si]) if ''.join(INT[c] for c in x[0][:9])=='W'*9 and ''.join(INT[c] for c in x[0][51:54])=='YBY' and ''.join(INT[c] for c in x[0][45:51])=='BBBBBB']
        print(si, round(t,2), 'ranks matching 113.3 facts', good[:5], 'of', len(B[si]))
print('lowest', min(B), round(s4[min(B)].t0,2))
