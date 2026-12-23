import sys,json,numpy as np
sys.path.insert(0,'/path/to/work/gh/caac/src')
from caac.pool_v1.io import load_pool_v1
from caac.pool_v1.replay import replay
from caac.pool_v1.config import config_from_dict
import glob
d=sys.argv[1]
rows,re_,meta,me_=load_pool_v1(d);assert not re_ and not me_
cfgd=json.load(open('/path/to/work/plat4/out_full/reports/phi_gsm8k__Phi-4-mini-instruct__Phi-4__tokens_params.json'))['config']
cfgd['cost']={'measure':'tokens','lambda':cfgd['cost']['lambda']}
cfg=config_from_dict(cfgd)
q=set(r.qid for r in rows if r.model==cfg.small)&set(r.qid for r in rows if r.model==cfg.big)
sub=[r for r in rows if r.model in (cfg.small,cfg.big) and r.qid in q]
rr=replay(sub,meta,cfg);inp=rr.audit_input
big=np.array([bool(x) for x in inp.big_error],float)
P=[p for p in inp.policies if p.name=='k2_tau0.75_cutnone_escalate'][0]
pe=np.array([float(x) for x in P.error])
D=pe-big
print(len(D),'mean D',D.mean(),'q',(D!=0).mean(),'plus',(D>0).sum(),'minus',(D<0).sum())
json.dump({'n':len(D),'meanD':float(D.mean()),'q':float((D!=0).mean()),'plus':int((D>0).sum()),'minus':int((D<0).sum())},open('gsm_D.json','w'))
