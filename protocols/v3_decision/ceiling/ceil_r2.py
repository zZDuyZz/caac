import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
src=open(os.path.join(HERE,'lib','r2grades.py')).read().split("def tol(")[0];exec(src)
from caac.pool_v1.audit import _order
from caac.pool_v1.ceiling import saving_ceiling,perfect_router_saving
from collections import defaultdict
c0=json.load(open(glob.glob(DD+'lock5_analysis/registered/reports/*.json')[0]))['config']
S=defaultdict(list);G={}
for r in new:
    if r.model==c0['small']: S[r.qid].append(r)
    if r.model==c0['big'] and r.draw==0: G[r.qid]=r
q=sorted(set(S)&set(G));q=[q[i] for i in _order(q,'caac-audit-v1')]
A=[min(x.cost_usd for x in S[i]) for i in q];B=[G[i].cost_usd for i in q];D=[min(int(not x.correct) for x in S[i])-int(not G[i].correct) for i in q]
cp=max(c0['cost']['c_max_big'],max(B))
print('R2 corrected: ceiling',saving_ceiling(A,B,D,eps=.02,delta=.1,big_max=cp),'perfect',perfect_router_saving(A,B,D,eps=.02))
