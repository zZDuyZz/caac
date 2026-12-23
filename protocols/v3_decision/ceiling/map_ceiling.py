import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
from uni import *
import runmap as rm
from caac.pool_v1.audit import _order
from fastceil import p_fast,perfect
from caac.pool_v1.ceiling import no_router_p
from caac.pool_v1.crossmap import pairs_for,measures_for
from concurrent.futures import ProcessPoolExecutor
V={k:v for k,v in rm.V.items() if not k[0].startswith('monkey')};L=rm.L
def one(job):
    name,mod=job;rows,_,meta,_=load_pool_v1(POOLS/name);by=defaultdict(dict);out=[]
    first=min(r.draw for r in rows)
    for r in rows:
        if r.draw==first: by[r.model][r.qid]=r
    for j,pair in enumerate(pairs_for(name,rows,L)):
        if j%4!=mod: continue
        S,G=by[pair['small']],by[pair['big']];q=sorted(set(S)&set(G));sub=list(S.values())+list(G.values())
        for ms in measures_for(name,sub,meta,pair,L):
            k=(name,pair['small'],pair['big'],ms['name'])
            if k not in V: continue
            qq=[q[i] for i in _order(q,'caac-audit-v1')];f=(lambda r:r.cost_usd) if ms['name']=='usd' else (lambda r:r.out_tokens or 0)
            lam=ms['cost'].get('lambda',1.) if ms['name']!='usd' else 1.
            A=[float(f(S[x])) for x in qq];B=[lam*float(f(G[x])) for x in qq];D=[int(not S[x].correct)-int(not G[x].correct) for x in qq]
            cap=max(rm.cap_of(sub,meta,pair,ms),max(B));m=V[k]
            if len(out)%25==0: assert abs(p_fast(A,B,D,eps=.02,s=.2,big_max=cap)-no_router_p(A,B,D,eps=.02,s=.2,big_max=cap))<1e-9
            out.append(dict(pool=name,small=k[1],big=k[2],measure=k[3],tier=m['tier'],verdict=m['verdict'],n=len(qq),n_map=m['n'],p_no_router=p_fast(A,B,D,eps=.02,s=.2,big_max=cap),perfect_router=perfect(A,B,D,.02),perfect_if_equal_quality=perfect(A,B,[0]*len(D),0.),small_cost_share=sum(A)/sum(B)))
    return out
if __name__=='__main__':
    names=sorted({k[0] for k in V});res=[]
    with ProcessPoolExecutor(2) as ex:
        for o in ex.map(one,[(n,m) for n in names for m in range(4)]): res+=o
    json.dump(res,open('map_ceiling.json','w'));from collections import Counter
    print(len(res),'of',len(V),'n equal',all(r['n']==r['n_map'] for r in res),Counter(r['verdict'] for r in res))
    for v in('GO','INCONCLUSIVE','NO-GO'):
        X=[r for r in res if r['verdict']==v];print(v,len(X),'no router',sum(r['p_no_router']<=.1 for r in X),'perfect could',sum(r['perfect_router']>=.2 for r in X))
    c=[r for r in res if r['verdict']=='NO-GO' and r['p_no_router']<=.1];print('min small cost share',min(r['small_cost_share'] for r in c),'no router & share<1:',sum(r['small_cost_share']<1 for r in c))
    g=[r['perfect_if_equal_quality']-r['perfect_router'] for r in res];print('quality lowers >=5pt',sum(x>=.05 for x in g)/len(g),'>=10',sum(x>=.1 for x in g)/len(g))
    print('overlap: no-router proven and perfect_router>=.2 (point):',sum(r['p_no_router']<=.1 and r['perfect_router']>=.2 for r in res))
