import sys,json
sys.path.insert(0,'/path/to/work/gh/caac/src')
import numpy as np
from caac.pool_v1.audit import rel_quality_go_p
def world(n,rng,Rbig=0.05,exc=0.025,q=0.10):
    # P(D=1)=a,P(D=-1)=b,a-b=exc,a+b=q ; big error Rbig; policy error = big + D
    a=(q+exc)/2;b=(q-exc)/2
    D=rng.choice([1,-1,0],size=n,p=[a,b,1-q])
    # big error given D: D=1 -> big right, policy wrong ; D=-1 -> big wrong, policy right ; D=0 -> both same
    Eb=np.zeros(n,int);Ep=np.zeros(n,int)
    Eb[D==-1]=1;Ep[D==1]=1
    z=D==0
    r0=(Rbig-b)/(1-q)   # P(both wrong | D=0) so that Eb mean = Rbig
    both=rng.random(n)<r0
    Eb[z&both]=1;Ep[z&both]=1
    return Ep,Eb
def run(n,a_s,eps_obs,reps,seed):
    rng=np.random.default_rng(seed);go=0
    for r in range(reps):
        Ep,Eb=world(n,rng)
        len_=(Ep==1)&(rng.random(n)<a_s)
        Epo=np.where(len_,0,Ep)
        D=(Epo-Eb).tolist()
        order=rng.permutation(n).tolist()
        go+= rel_quality_go_p(D,eps_obs,order,0.10,'fixed_n')<=0.10
    return go/reps
eps=0.02;Rbig=0.05
out=[]
for n in (1000,3000):
    for a in (0.0,0.05,0.10,0.20):
        e1=eps; e2=eps*(1-a)-a*Rbig
        r=dict(n=n,a=a,eps_plain=e1,eps_adj=round(e2,5),wrongGO_plain=run(n,a,e1,1500,1),wrongGO_adj=run(n,a,e2,1500,2) if e2>0 else None)
        # power at a true feasible policy (exc=0.0, leniency same) with adjusted eps
        print(r,flush=True);out.append(r)
json.dump(out,open('n5a1_result.json','w'),indent=1)
