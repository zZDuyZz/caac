import sys,time,random,json
sys.path.insert(0,'/path/to/work/gh/caac/src')
import numpy as np
from caac.pool_v1.audit import rel_quality_go_p
from n2 import n_exact, asym
PW=0.8**0.5
def power(n,eps,q,level,reps,seed):
    rng=np.random.default_rng(seed); g=eps/2; D_mean=eps-g
    a=(q+D_mean)/2;b=(q-D_mean)/2
    ok=0
    for r in range(reps):
        D=rng.choice([1,-1,0],size=n,p=[a,b,1-q]).tolist()
        order=rng.permutation(n).tolist()
        if rel_quality_go_p(D,eps,order,level,'fixed_n')<=level: ok+=1
    return ok/reps
def need(eps,q,K,reps=150):
    level=0.10/K
    lo=int(asym(eps,q,level,PW)*0.8); hi=int(asym(eps,q,level,PW)*3.5)
    # bisection on n for power>=PW (monotone in expectation)
    while hi-lo>max(20,lo//25):
        mid=(lo+hi)//2
        if power(mid,eps,q,level,reps,mid)>=PW: hi=mid
        else: lo=mid
    return hi
res=[]
for eps,q in [(0.10,0.25),(0.05,0.10),(0.02,0.10)]:
    for K in (1,50):
        t=time.time()
        n_aud=need(eps,q,K)
        lvl=0.10/K
        n_as=asym(eps,q,lvl,PW)
        n_ex=n_exact(eps,q,lvl,PW,20,6000) if (eps>=0.05 and K==1) else None
        r=dict(eps=eps,q=q,K=K,audit=n_aud,asym_oracle=round(n_as),exact_NP=n_ex,ratio=round(n_aud/n_as,2),sec=round(time.time()-t))
        print(r,flush=True);res.append(r)
json.dump(res,open('n2_result.json','w'),indent=1)
