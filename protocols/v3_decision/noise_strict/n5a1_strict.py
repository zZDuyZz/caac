"""N5-A1 with a strict grader on the large model: each correct large-model answer (on a served question) is graded wrong w.p. c.
Compares eps'=eps(1-a)-a*Rbig with eps''=eps' - c(1-Rbig)."""
import sys,json;sys.path.insert(0,'/path/to/work/gh/caac/src')
import numpy as np
from caac.pool_v1.audit import rel_quality_go_p
sys.argv=['x']
src=open('/path/to/work/l4/n5/n5a1.py').read().split('def run')[0];exec(src)
def run(n,a,c,e,reps,seed):
    rng=np.random.default_rng(seed);go=0
    for _ in range(reps):
        Ep,Eb=world(n,rng)
        Epo=np.where((Ep==1)&(rng.random(n)<a),0,Ep);Ebo=np.where((Eb==0)&(rng.random(n)<c),1,Eb)
        go+=rel_quality_go_p((Epo-Ebo).tolist(),e,rng.permutation(n).tolist(),0.10,'fixed_n')<=0.10
    return go/reps
out=[]
for n in(1000,3000):
    for a,c in((0,.01),(.05,.01),(.10,.005)):
        e1=.02*(1-a)-a*.05;e2=e1-c*.95
        r=dict(n=n,a=a,c=c,eps1=e1,eps2=e2,plain=run(n,a,c,.02,1500,1),adj_a=run(n,a,c,e1,1500,2),adj_ac=run(n,a,c,e2,1500,3) if e2>-.02 else None)
        print(r,flush=True);out.append(r)
json.dump(out,open('/path/to/work/read4/n5a1_strict.json','w'),indent=1)
