import sys,json,ctypes as C,numpy as np
sys.path.insert(0,'/path/to/work/gh/caac/src')
from caac.pool_v1.io import load_pool_v1
from caac.pool_v1.replay import replay
from caac.pool_v1.config import config_from_dict
from caac.pool_v1 import crossmap as X, audit as A
from caac.pool_v1.lock import load_lock
L=C.CDLL('/path/to/work/a2/bet.so');dp=np.ctypeslib.ndpointer(float)
L.bet.argtypes=[dp,C.c_int,C.c_double,C.c_double,C.c_double];L.bet.restype=C.c_double
G='/path/to/work/gh/caac/protocols/'
conf=[]
for l in open('/tmp/m4x/map_rel38.jsonl'):
    r=json.loads(l)
    if r['pool']=='lurume_mmlu_pro' and r['verdict']=='GO':conf.append(('/tmp/m4x/pools_m4/lurume_mmlu_pro',G+'audit_lock_v3.json',r['small'],r['big'],r['measure']))
for r in json.load(open(G+'v3_decision/rb/n4a_rows.json')):
    if r['pool'] in('mmlu','hellaswag') and r['verdict']=='GO':conf.append(('/path/to/work/n4/pools/rb_'+r['pool'],G+'v3_decision/rb/audit_lock_v3_n4rb.json',r['small'],r['big'],'usd'))
print(len(conf),'configs');NS=[250,500,1000,2000,4000,8000];REPS=200;eps,s,de=.02,.20,.10
rng=np.random.default_rng(20261222);cache={};out=[]
def ok(D,d,lo,hi,lv):
    T=np.log(1/lv)
    if D.mean()>eps:return False
    return L.bet(eps-D,len(D),eps-1,eps+1,lv)>=T and L.bet(d,len(d),lo,hi,lv)>=T
for d,lk,sm,bg,ms in conf:
    if d not in cache:cache={d:load_pool_v1(d)}
    rows,_,meta,_=cache[d];LK=load_lock(lk)
    q=X.common_questions(rows,sm,bg);sub=[r for r in rows if r.model in(sm,bg) and r.qid in q];pair={'small':sm,'big':bg}
    m=[x for x in X.measures_for(d.split('/')[-1],sub,meta,pair,LK) if x['name']==ms][0]
    cfg=config_from_dict({'small':sm,'big':bg,'cost':m['cost'],'policies':X.policy_grid(sub,meta,pair,LK),'alpha':.1,'delta':.1,'s':.2,'eps':.02,'claim':'relative','design':'v3','rel_mode':'fixed_n','cost_test':'betting','salt':'caac-audit-v1'})
    inp=replay(sub,meta,cfg).audit_input;P=inp.policies;K=len(P);n=len(inp.qids)
    B=np.array(inp.big_cost,float);eb=np.array(inp.big_error,float)
    D=np.array([np.array(p.error,float)-eb for p in P]);c=np.array([p.cost for p in P],float);dd=(1-s)*B-c
    lo=[A.policy_lo(inp,p,s) for p in P];_,hi=A.structural_range(inp.small_max,inp.big_max,s)
    od=np.array(A._order(inp.qids,'caac-audit-v1'));full=any(ok(D[k][od].copy(),dd[k][od].copy(),lo[k],hi,de/K) for k in range(K))
    rec=dict(pool=d.split('/')[-1],small=sm,big=bg,measure=ms,n=n,K=K,full_go=bool(full),res={})
    for N in NS:
        w=a=b=0
        for _ in range(REPS):
            ix=rng.permutation(n)[:N];w+=any(ok(D[k][ix].copy(),dd[k][ix].copy(),lo[k],hi,de/K) for k in range(K))
            i1,i2=ix[:N//2],ix[N//2:]
            md=D[:,i1].mean(1);mdd=dd[:,i1].mean(1)
            z=np.minimum((eps-md)/(D[:,i1].std(1)+1e-3),mdd/(dd[:,i1].std(1)+1e-12))
            k=int(z.argmax());a+=ok(D[k][i2].copy(),dd[k][i2].copy(),lo[k],hi,de)
            f=[k for k in range(K) if md[k]<=eps and mdd[k]>=0]
            if f:
                k=min(f,key=lambda k:c[k][i1].mean());b+=ok(D[k][i2].copy(),dd[k][i2].copy(),lo[k],hi,de)
        rec['res'][N]=[w/REPS,a/REPS,b/REPS]
    print(rec,flush=True);out.append(rec);json.dump(out,open('e3.json','w'),indent=1)
for N in NS:print(N,np.mean([r['res'][N] for r in out],axis=0).round(3))
