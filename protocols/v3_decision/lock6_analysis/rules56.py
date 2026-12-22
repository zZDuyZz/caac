"""Standard rules on the two registered voting cascades (full data). Exploratory, after the openings. Usage: python rules56.py OUT.json NAME=POOLDIR:LOCK ..."""
import sys,json
from pathlib import Path
import numpy as np
import bl_methods as M
from caac.pool_v1 import crossmap as X
from caac.pool_v1.lock import load_lock
from caac.pool_v1.io import load_pool_v1
from caac.pool_v1.replay import replay
import inspect
sys.path.insert(0,M.REPO+'/protocols/v3_decision/m4');import m4_run as M4
out={}
for a in sys.argv[2:]:
    name,rest=a.split('=');pool,lock,mp=rest.split(':')
    M4._init(str(Path(pool).parent),lock);x=json.loads(open(mp).readline())
    sub,meta,cfg,F=M4._build(x);inp=replay(sub,meta,cfg).audit_input
    from caac.pool_v1.audit import _order,structural_range
    o=_order(inp.qids,cfg.salt);be=np.array(inp.big_error,float);B=np.array(inp.big_cost,float)
    D=np.array([p.error for p in inp.policies],float)-be;C=np.array([p.cost for p in inp.policies],float);d=.8*B-C;lo,hi=structural_range(inp.small_max,inp.big_max,cfg.s)
    D=D[:,o][None];d=d[:,o][None];mc=C.mean(1)[None];nm=[p.name for p in inp.policies];r={}
    for m in('naive','clt','clt_bonf','hoeff_bonf','ltt_hb','crc','holdout'):
        p,ch=getattr(M,m)(D,d,mc,lo,hi);r[m]={'go':bool(ch[0]>=0),'chosen':nm[ch[0]] if ch[0]>=0 else None,'passes':[n for n,k in zip(nm,p[0]) if k]}
    out[name]={'n':D.shape[-1],'policies':len(nm),'rules':r,'official':[x['verdict'],x['chosen']]}
json.dump(out,open(sys.argv[1],'w'),indent=1)
for k,v in out.items():
    print(k,v['n'],v['official'])
    for m,z in v['rules'].items():print('  ',m,z['go'],z['chosen'])
