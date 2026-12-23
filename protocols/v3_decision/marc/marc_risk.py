import sys,os,json,gzip,numpy as np
from multiprocessing import Pool
RR="/path/to/work/gh/caac/protocols/v3_decision/relative_rounds"
for p in("v311","v39","bl"):sys.path.insert(0,f"{RR}/{p}")
sys.path.insert(0,"/path/to/work/gh/caac/protocols/v3_decision/baselines");sys.path.insert(0,"/path/to/work/marc")
import v311_methods as C,v39_w2 as X,bl_w2 as W2,bl_marc as K
M4=W2.M4;M=W2.M;REPS=1000;B=100
R=[json.loads(l) for l in gzip.open("/path/to/work/gh/caac/protocols/v3_decision/baselines/results/bl_w2.jsonl.gz","rt")]
KEEP={r['config'] for r in R if max(r['w2'][n]['clt_bonf'][1] for n in('250','500'))>=5}
def run(x):
    D,d,Cc,lo,hi,lo_pol,names,cfg=X.extract(x);P,N=D.shape;Df=D.astype(float);feas=(D.sum(1)/N<=.02+1e-12)&(d.mean(1)>=-1e-9*max(1.,hi));cid=M4.config_id(x)
    res=dict(config=cid,any_feasible=bool(feas.any()),cells={})
    for n in(250,500):
        c={}
        for b in range(0,REPS,B):
            idx=np.stack([np.random.default_rng(W2.seed_of("MARC-risk",cid,n,r)).integers(0,N,n) for r in range(b,b+B)])
            Ds=np.transpose(Df[:,idx],(1,0,2));ds=np.transpose(d[:,idx],(1,0,2));mc=np.transpose(Cc[:,idx],(1,0,2)).mean(-1)
            o={'clt_bonf':M.run_all(Ds,ds,mc,lo,hi)['clt_bonf'],'marc_s0':K.run_studies(Ds,ds,mc,W2.seed_of("MARC-riskB",cid,n,b)%(2**31))[0]['marc_s0']}
            for v,(_,ch) in C.run_cands(Ds,ds,mc,lo_pol,lo,hi,names=("H1","F2")).items():o[v]=ch
            for k,ch in o.items():
                ch=np.asarray(ch);go=ch>=0;vi=go&~feas[np.maximum(ch,0)];a=c.setdefault(k,[0,0,0]);a[0]+=int(go.sum());a[1]+=int(vi.sum());a[2]+=int((go&~vi).sum())
        res['cells'][str(n)]=c
    return res
if __name__=="__main__":
    cf=[c for c in M4.select('/tmp/m4x/map_rel38.jsonl') if M4.config_id(c) in KEEP];print(len(cf),flush=True);out=[]
    with Pool(2,initializer=W2._init,initargs=('/tmp/m4x/pools_m4',M.REPO+'/protocols/audit_lock_v3.json')) as P:
        for r in P.imap(run,cf):
            out.append(r);json.dump(out,open('/path/to/work/marc/marc_risk.json','w'),indent=1);print(len(out),r['config'][:60],{n:{k:v[1] for k,v in c.items()} for n,c in r['cells'].items()},flush=True)
    print('DONE')
