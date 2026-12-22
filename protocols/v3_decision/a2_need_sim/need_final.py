"""One set of sample sizes for the paper: quality test, power sqrt(0.8), policy errs eps/2 more; 10,000 repetitions, bisection to 1%."""
import ctypes as C,json,sys
from multiprocessing import Pool
def f(a):
    eps,th,K=a;L=C.CDLL('./bet.so');L.power.argtypes=[C.c_int]+[C.c_double]*4+[C.c_int];L.power.restype=C.c_double;L.seed.argtypes=[C.c_uint64]
    L.seed(int(eps*1e4)*1000003+int(th*100)*1009+K);PW=.8**.5;lv=.10/K;p=lambda n,r:L.power(n,eps,th,eps/2,lv,r)
    hi=100
    while p(hi,1000)<PW:hi=int(hi*1.5)
    lo,hi=int(hi/1.7),int(hi*1.08)
    while hi-lo>max(3,.01*lo):
        m=(lo+hi)//2
        if p(m,10000)>=PW:hi=m
        else:lo=m
    return dict(eps=eps,theta=th,K=K,n=hi)
J=[(e,.10,K) for e in(.02,.03,.05,.10) for K in(1,10,50,200)]+[(e,t,K) for e in(.02,.05,.10) for t in(.05,.20,.40) for K in(1,50) if t>e/2]
J=[j for j in J if not(j[0]==.10 and j[1]==.05)]
with Pool(2) as P:
    R=[]
    for r in P.imap_unordered(f,sorted(J,key=lambda j:-j[1]/j[0]**2)):
        R.append(r);print(r,flush=True);json.dump(sorted(R,key=lambda r:(r['eps'],r['theta'],r['K'])),open('need_final.json','w'),indent=1)
print('DONE')
