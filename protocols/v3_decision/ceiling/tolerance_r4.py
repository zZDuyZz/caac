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
a=0;k=1
while k<=60:
    x=k/200;e=.02*(1-x)-x*up
    if e<=0 or rel_quality_go_p(Dd,e,o,.1,'fixed_n')>.1: break
    a=x;k+=1
T=json.load(open('tolerance.json'));T['R4']=dict(verdict='GO',s_star=.32,n=n,big_error=Rb,big_error_upper=up,tolerated_leniency=a);json.dump(T,open('tolerance.json','w'),indent=1);print(T['R4'])
