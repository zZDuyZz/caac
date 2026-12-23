import sys,json,numpy as np
sys.path.insert(0,'/path/to/work/gh/caac/src')
from caac.pool_v1.gap import betting_pass_rate, m_saving
exec(open('gsm_bound.py').read().split("print(len(D)")[0].replace("d=sys.argv[1]","d='/path/to/work/plat4/full/H1/phi_gsm8k'"))
eps=0.02
x=eps-D
for m in (3000,5400,10000,36000):
    print(m,'fixed_n cap0.9',betting_pass_rate(x,m,eps-1.0,0.002,B=300,cap=0.9,fixed_n_hi=eps+1.0),'anytime cap0.5',betting_pass_rate(x,m,eps-1.0,0.002,B=300,cap=0.5),flush=True)
print('---- shifted')
import math
Da=np.asarray(D,float);n=len(Da)
for sd in (0,1):
    Ds=Da+sd*Da.std()/math.sqrt(n);xs=eps-Ds
    for tgt in (0.8,0.8**0.5):
        r=m_saving(xs,eps-1.0,0.002,tgt,cap=0.9,fixed_n_hi=eps+1.0)
        print('shift',sd,'power',round(tgt,3),'n_quality',r,flush=True)
