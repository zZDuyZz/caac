"""Saving ceiling as a function of the tolerance eps for R1 to R3 (Figure 9). Writes frontier.json."""
import os,sys
ME=os.path.dirname(os.path.abspath(__file__))
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
from uni import *
import glob
from caac.pool_v1.audit import _order
from caac.pool_v1.io import *  # noqa
D3=R+'/protocols/v3_decision/'
src=open(os.path.join(ME,'tolerance_r2_corrected.py')).read().split("def tol(")[0];exec(src)   # gives `new`: R2 rows with corrected grades
from caac.pool_v1.io import load_pool_v1
def abd(rows,small,big,usd,lam):
    S=defaultdict(list);G={}
    for r in rows:
        if r.model==small and (usd or r.draw==0): S[r.qid].append(r)
        if r.model==big and r.draw==0: G[r.qid]=r
    q=sorted(set(S)&set(G));f=(lambda r:r.cost_usd) if usd else (lambda r:r.out_tokens)
    A=np.array([min(f(x) for x in S[i]) for i in q],float);B=np.array([lam*f(G[i]) for i in q],float)
    D=np.array([min(int(not x.correct) for x in S[i])-int(not G[i].correct) for i in q])
    return A,B,D
def ceil(A,B,D,e):
    m=B.mean();f=lambda k:np.minimum(B,A+k*D).mean()-k*e
    lo,hi=0.,1e4*m
    for _ in range(200):
        x,y=lo+(hi-lo)/3,hi-(hi-lo)/3
        if f(x)<f(y): lo=x
        else: hi=y
    return 1-max(f(0.),f((lo+hi)/2))/m
cfg1=json.load(open(D3+'confirm_c_analysis_mv/map_full/reports/phi_gsm8k__Phi-4-mini-instruct__Phi-4__tokens_params.json'))['config']
cfg2=json.load(open(glob.glob(D3+'lock5_analysis/registered/reports/*.json')[0]))['config']
cfg3=json.load(open(D3+'lock6_analysis/report_main.json'))['config']
rows1=load_pool_v1(Path(WORK+'/ver/l4re_full/phi_gsm8k'))[0]
rows3=load_pool_v1(Path(WORK+'/lock6/open/mmp_mmlupro'))[0]
lam=cfg1['cost']['lambda']
P={'R1 (tokens x params)':abd(rows1,cfg1['small'],cfg1['big'],False,lam),
   'R1 (raw tokens)':abd(rows1,cfg1['small'],cfg1['big'],False,1.),
   'R2 (dollars)':abd(new,cfg2['small'],cfg2['big'],True,1.),
   'R3 (dollars)':abd(rows3,cfg3['small'],cfg3['big'],True,1.)}
E=np.round(np.arange(0,0.1001,0.0025),4)
out={k:[ceil(*v,e) for e in E] for k,v in P.items()}
out['eps']=list(E);out['n']={k:len(v[1]) for k,v in P.items()}
json.dump(out,open(os.path.join(ME,'frontier.json'),'w'),indent=0)
for k in P: print(k,out['n'][k],'eps=.02',round(out[k][8],3),'eps=.05',round(out[k][20],3))
