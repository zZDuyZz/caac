import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
from uni import *
import runmap as rm
from fastceil import p_fast,perfect
from caac.pool_v1.audit import _order
from caac.pool_v1.ceiling import saving_ceiling,perfect_router_saving
import random,functools
out={}
# ceilings of the registered pairs
def pairs(pool,small,big,usd,lam,cap):
    rows,_,meta,_=load_pool_v1(Path(pool));S=defaultdict(list);G={}
    for r in rows:
        if r.model==small and (usd or r.draw==0): S[r.qid].append(r)
        if r.model==big and r.draw==min(x.draw for x in rows[:1])*0: G[r.qid]=r
    q=sorted(set(S)&set(G));q=[q[i] for i in _order(q,'caac-audit-v1')];f=(lambda r:r.cost_usd) if usd else (lambda r:r.out_tokens)
    A=[float(min(f(x) for x in S[i])) for i in q];B=[lam*float(f(G[i])) for i in q];D=[min(int(not x.correct) for x in S[i])-int(not G[i].correct) for i in q]
    return A,B,D,max(cap,max(B))
D3=R+'/protocols/v3_decision/'
for nm,pool,cfg in (('R1',WORK+'/ver/l4re_full/phi_gsm8k',D3+'confirm_c_analysis_mv/map_full/reports/phi_gsm8k__Phi-4-mini-instruct__Phi-4__tokens_params.json'),('R2',WORK+'/lock5/re_anyw/rbg_gsm8k',None),('R3',WORK+'/lock6/open/mmp_mmlupro',D3+'lock6_analysis/report_main.json')):
    import glob
    c=json.load(open(cfg or glob.glob(D3+'lock5_analysis/registered/reports/*.json')[0]))['config'];usd=c['cost']['measure']=='usd'
    lam=1. if usd else c['cost']['lambda'];cap=c['cost'].get('c_max_big') or lam*8192
    A,B,D,cp=pairs(pool,c['small'],c['big'],usd,lam,cap);e=c['eps']
    out[nm]=dict(n=len(B),eps=e,ceiling=saving_ceiling(A,B,D,eps=e,delta=.1,big_max=cp),perfect_router=perfect_router_saving(A,B,D,eps=e),ceiling_eps2=saving_ceiling(A,B,D,eps=.02,delta=.1,big_max=cp));print(nm,out[nm],flush=True)
    if nm=='R1':
        B1=[b/lam for b in B];out['R1_lambda1']=dict(ceiling=saving_ceiling(A,B1,D,eps=.02,delta=.1,big_max=8192.),perfect_router=perfect_router_saving(A,B1,D,eps=.02));print(out['R1_lambda1'])
# error rate at the boundary and power, on worlds resampled from the map
res=json.load(open('map_ceiling.json'));random.seed(1);cand=[r for r in res if -.5<r['perfect_router']<.95 and 300<=r['n']<5000 and r['measure']!='tokens_params'];pick=random.sample(cand,100)
rng=np.random.default_rng(3);bad=[];pw=[]
@functools.lru_cache(6)
def load(n):
    rows,_,meta,_=load_pool_v1(POOLS/n);by=defaultdict(dict);f=min(r.draw for r in rows)
    for r in rows:
        if r.draw==f: by[r.model][r.qid]=r
    return by,rows,meta
for r in sorted(pick,key=lambda r:r['pool']):
    by,rows,meta=load(r['pool']);S,G=by[r['small']],by[r['big']];q=sorted(set(S)&set(G));f=(lambda x:x.cost_usd) if r['measure']=='usd' else (lambda x:x.out_tokens or 0)
    A=np.array([f(S[x]) for x in q],float);B=np.array([f(G[x]) for x in q],float);D=np.array([int(not S[x].correct)-int(not G[x].correct) for x in q])
    cap=max((meta.caps or {}).get(r['big'],0),B.max()) if r['measure']!='usd' else 3*B.max();c=perfect(A,B,D,.02)
    for sh,sink in((0,bad),(.15,pw)):
        sink.append(np.mean([p_fast(A[i],B[i],D[i],eps=.02,s=min(.99,c+sh),big_max=cap)<=.1 for i in (rng.integers(0,len(q),len(q)) for _ in range(200))]))
out['boundary']=dict(worlds=len(bad),runs=200,max_false=float(max(bad)),mean_false=float(np.mean(bad)));out['power_15_points']=dict(mean=float(np.mean(pw)),median=float(np.median(pw)))
print(out['boundary'],out['power_15_points']);json.dump(out,open('ceiling_checks.json','w'),indent=1)
