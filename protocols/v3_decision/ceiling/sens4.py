import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
from uni import *
sys.path[:0]=[R+'/protocols/v3_decision/live1',R+'/scripts']
from analyze_live1 import grade_text
from caac.pool_v1.audit import _order,rel_quality_go_p
from fastceil import perfect
from caac.pool_v1.ceiling import saving_ceiling
D4=R+'/protocols/v3_decision/live1/'
g=json.load(open(D4+'gold_live1.json'));q=[x.strip() for x in open(D4+'qids_live1_gsm8k_train_3973.txt') if x.strip()]
rd=lambda f:{r['qid']:r for r in map(json.loads,gzip.open(D4+'results/'+f,'rt'))}
P,B=rd('policy.jsonl.gz'),rd('big_only.jsonl.gz')
ep=[int(not grade_text(P[i]['small'][0]['text'] if P[i]['served']=='small' else P[i]['big']['text'],g[i])) for i in q];eb=[int(not grade_text(B[i]['big']['text'],g[i])) for i in q]
print(sum(ep),sum(eb));Dd=[a-b for a,b in zip(ep,eb)];o=_order(q,'caac-audit-v1');n=len(q);Rb=sum(eb)/n;up=Rb+1.645*(Rb*(1-Rb)/n)**.5

from caac.pool_v1.audit import rel_legs
LAM=14.7/3.8
S=[sum(d['out'] for d in P[i]['small']) for i in q];E=[P[i]['big']['out'] if P[i]['big'] else 0 for i in q];Y=[B[i]['big']['out'] for i in q]
def go(eps,s,dl):
    d=[(1-s)*LAM*y-(x+LAM*e) for x,e,y in zip(S,E,Y)];lo=-(2*1024+LAM*8192);pq,ps,_,_=rel_legs(Dd,d,eps,o,dl,lo,lo,(1-s)*LAM*8192,'fixed_n');return pq<=dl and ps<=dl,pq,ps
for dl in(.1,.05,.01): print('R4 delta',dl,go(.02,.2,dl))
for e in(.005,.01,.015,.02): print('R4 eps',e,go(e,.2,.1))
