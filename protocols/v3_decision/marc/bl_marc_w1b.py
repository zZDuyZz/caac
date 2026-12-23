"""The paper's two modes (H1 anytime, F2 fixed-n) on the SAME synthetic draws as bl_marc_w1.py. Usage: python bl_marc_w1b.py REPS OUT.json"""
import sys,json,numpy as np
from multiprocessing import Pool
RR="/path/to/work/gh/caac/protocols/v3_decision/relative_rounds"
for p in ("v311","v39","bl"):sys.path.insert(0,f"{RR}/{p}")
sys.path.insert(0,"/path/to/work/gh/caac/protocols/v3_decision/baselines")
import v311_methods as C, bl_w1 as W, bl_methods as BM
R=W.R
def lo_pol(name):
    pols,kind,_=R.SCEN[name];b=R.cap(kind,R.MEAN_B);return np.array([-(c*R.cap(kind,R.MEAN_A)+BM.S*b) for c,*_ in pols])
def cell(a):
    name,n,r0,r1=a;X=[W.draw(name,n,r) for r in range(r0,r1)]
    o=C.run_cands(np.stack([x[0] for x in X]),np.stack([x[1] for x in X]),np.stack([x[2] for x in X]),lo_pol(name),X[0][3],X[0][4],names=("H1","F2"))
    return name,n,{v:np.asarray(c).tolist() for v,(_,c) in o.items()}
if __name__=="__main__":
    reps=int(sys.argv[1]);names=[x for x in R.SCEN if not x.startswith("X2")];acc={}
    with Pool(2) as P:
        for nm,n,o in P.imap_unordered(cell,[(nm,n,r,min(reps,r+25)) for nm in names for n in R.NS for r in range(0,reps,25)]):
            for v in o:acc.setdefault((nm,n),{}).setdefault(v,[]).extend(o[v])
    out=[]
    for nm in names:
        cl,fe=W.feasible(nm)
        for n in R.NS:
            row=dict(scenario=nm,n=n,reps=reps,claim_true=bool(cl))
            for v,ch in acc[(nm,n)].items():
                ch=np.array(ch);go=ch>=0;vi=go&~fe[np.maximum(ch,0)];row[v]=dict(go=int(go.sum()),false_go=int(vi.sum()),power=int((go&~vi).sum()))
            out.append(row)
    json.dump(dict(reps=reps,cells=out),open(sys.argv[2],"w"),indent=1)
