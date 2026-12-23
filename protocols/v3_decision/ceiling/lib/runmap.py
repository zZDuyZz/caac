import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,HERE]
from uni import *
from caac.pool_v1.audit import _order
from caac.pool_v1.crossmap import policy_grid,common_questions,pairs_for,included,source_of
from concurrent.futures import ProcessPoolExecutor
L=load_lock(str(LOCK[0]))
M=[json.loads(l) for l in open(R+'/protocols/v3_decision/s5/map_rel313.jsonl')]
V={(m['pool'],m['small'],m['big'],m['measure']):m for m in M}
def cap_of(rows,meta,pair,ms):
    from caac.pool_v1.crossmap import max_unit_price
    caps=meta.caps or {}
    mx=max((r.out_tokens or 0) for r in rows if r.model==pair['big']); cb=max(caps.get(pair['big'],mx),mx)
    return ms['cost'].get('c_max_big') or cb*ms['cost'].get('lambda',1.)
def pool(name):
    rows,_,meta,_=load_pool_v1(POOLS/name);out=[];by=defaultdict(dict)
    for r in rows:
        if r.draw==0: by[r.model][r.qid]=r
    for pair in pairs_for(name,rows,L):
        keys=[k for k in V if k[:3]==(name,pair['small'],pair['big'])]
        if not keys: continue
        S,G=by[pair['small']],by[pair['big']];q=sorted(set(S)&set(G))
        sub=list(S.values())+list(G.values())
        for ms in measures_for(name,sub,meta,pair,L):
            k=(name,pair['small'],pair['big'],ms['name'])
            if k not in V: continue
            o=_order(q,'caac-audit-v1');qq=[q[i] for i in o]
            f=(lambda r:r.cost_usd) if ms['name']=='usd' else (lambda r:r.out_tokens)
            if any(f(S[x]) is None or f(G[x]) is None for x in qq): continue
            lam=ms['cost'].get('lambda',1.)
            A=np.array([f(S[x]) for x in qq],float);B=np.array([f(G[x]) for x in qq],float)*(lam if ms['name']!='usd' else 1)
            D=np.array([(not S[x].correct)*1.-(not G[x].correct)*1. for x in qq])
            cap=cap_of(sub,meta,pair,ms)
            m=V[k]
            out.append(dict(pool=name,small=k[1],big=k[2],measure=k[3],tier=m['tier'],verdict=m['verdict'],n=len(qq),nmap=m['n'],p=uni_p(A,B,D,cap,.02,.2),ceil=ceiling(A,B,D,.02),a=A.mean()/B.mean(),ex=D.mean(),capr=cap/B.mean()))
    return out
if __name__=='__main__':
    t=time.time();names=sorted({k[0] for k in V})
    with ProcessPoolExecutor(2) as ex: res=[x for o in ex.map(pool,names) for x in o]
    json.dump(res,open('map_uni.json','w'));print(len(res),'of',len(V),time.time()-t)
    from collections import Counter
    for tier in('primary','secondary'):
        T=[r for r in res if r['tier']==tier]
        print(tier,len(T));
        for v in('GO','INCONCLUSIVE','NO-GO'):
            X=[r for r in T if r['verdict']==v]
            print(' ',v,len(X),'oracle point-ceiling<20%:',sum(r['ceil']<.2 for r in X),'certified no router p<=.10:',sum(r['p']<=.1 for r in X),'median ceiling',np.median([r['ceil'] for r in X]) if X else None)
