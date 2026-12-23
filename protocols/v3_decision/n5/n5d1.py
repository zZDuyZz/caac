import sys,os,json,time,zlib,dataclasses
from multiprocessing import Pool
import numpy as np
RR="/path/to/work/gh/caac/protocols/v3_decision/relative_rounds"
for p in ("v311","v39","bl"): sys.path.insert(0,os.path.join(RR,p))
sys.path.insert(0,"/path/to/work/gh/caac/protocols/v3_decision/baselines")
sys.path.insert(0,"/path/to/work/gh/caac/src")
import v311_methods as C
import v39_w2 as X
import bl_w2 as W2
M4=W2.M4
STATE={"kind":None,"f":0.0,"seed":0,"small":None,"big":None}
_orig=M4._build
def _noisy_build(x):
    sub,meta,cfg,F=_orig(x)
    k,f=STATE["kind"],STATE["f"]
    if k is None or f==0: return sub,meta,cfg,F
    rng=np.random.default_rng(zlib.crc32(f"{M4.config_id(x)}|{k}|{f}|{STATE['seed']}".encode()))
    u=rng.random(len(sub)); out=[]
    for r,ui in zip(sub,u):
        c=r.correct
        if k=="S" and ui<f: c=not c
        elif k=="Ls" and r.model==x["small"] and not c and ui<f: c=True
        elif k=="Lb" and r.model==x["big"] and not c and ui<f: c=True
        out.append(dataclasses.replace(r,correct=c) if c!=r.correct else r)
    return out,meta,cfg,F
M4._build=_noisy_build
def audit(x):
    D,d,Cc,lo,hi,lo_pol,names,cfg=X.extract(x)
    P,N=D.shape
    o=C.run_cands(D.astype(float)[None],d[None],Cc.mean(axis=1)[None],lo_pol,lo,hi,names=("F2",))
    verd,ch=o["F2"]
    return str(verd[0]),(names[int(ch[0])] if int(ch[0])>=0 else None),D,d,names,hi
def run_config(x):
    cid=M4.config_id(x); STATE.update(kind=None,f=0.0)
    v0,ch0,D0,d0,names0,hi=audit(x)
    P,N=D0.shape
    tD=D0.sum(axis=1)/N; td=d0.mean(axis=1)
    feas=(tD<=0.02+1e-12)&(td>=-1e-9*max(1.0,hi))
    seD=np.sqrt(np.maximum(D0.var(axis=1),1e-12)/N); sed=np.sqrt(np.maximum(d0.var(axis=1),1e-12)/N)
    zb=float(np.min(np.maximum((tD-0.02)/seD,-td/sed)))
    res={"config":cid,"clean":v0,"clean_chosen":ch0,"any_feasible":bool(feas.any()),"z_best":zb,"P":P,"N":N,"runs":{}}
    fe={n:bool(feas[i]) for i,n in enumerate(names0)}
    for k in ("S","Ls","Lb"):
        for f in (0.02,0.05,0.10):
            lst=[]
            for s in (0,1,2):
                STATE.update(kind=k,f=f,seed=s)
                v,ch,_,_,nm,_=audit(x)
                assert nm==names0
                lst.append([v,ch,(fe[ch] if ch else None)])
            res["runs"][f"{k}|{f}"]=lst
    STATE.update(kind=None,f=0.0)
    return res
def main():
    pools,mp,outp,limit=sys.argv[1],sys.argv[2],sys.argv[3],int(sys.argv[4])
    lock=os.path.join(W2.M.REPO,"protocols","audit_lock_v3.json")
    cfgs=M4.select(mp)[:limit]
    t0=time.time();n=0
    with Pool(2,initializer=W2._init,initargs=(pools,lock)) as P, open(outp,"w") as fo:
        for r in P.imap_unordered(run_config,cfgs,chunksize=1):
            fo.write(json.dumps(r)+"\n");fo.flush();n+=1
            if n%10==0: print(n,round(time.time()-t0),flush=True)
    print("done",n,round(time.time()-t0))
if __name__=="__main__": main()
