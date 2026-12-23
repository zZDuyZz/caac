import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
import sys;
from uni import *
from caac.pool_v1.config import config_from_dict
from caac.pool_v1.report import make_report
import copy,glob,csv,collections
H=WORK+'/';DD=R+'/protocols/v3_decision/'
def load(p):
    rows,_,meta,_=load_pool_v1(Path(p));return rows,meta
rows,meta=load(H+'lock5/re_sent/rbg_gsm8k'); anyw,_=load(H+'lock5/re_anyw/rbg_gsm8k')
B='gpt-4-1106-preview'
any_big={x.qid:x.correct for x in anyw if x.model==B}
V=list(csv.DictReader(open(DD+'reader_check_1222/verdicts.csv')))
bad={'rbgsm_'+v['item'][5:] for v in V if v['item'].startswith('L5-S-') and v['settled']=='wrong'}
br={'rbgsm_'+v['item'][5:] for v in V if v['item'].startswith('L5-B-') and v['settled']=='right'}
miss={'rbgsm_00b602c56ee22a84','rbgsm_50be39d0a3584f67','rbgsm_7860d1594358f8f3'}
print(len(bad),len(br),'grader miss',len(miss))
def fix(x):
    if x.model==B and x.qid in br: return 1
    if x.model!=B and (x.qid in bad or x.qid in br-miss): return 0
    return x.correct
import dataclasses
new=[dataclasses.replace(x,correct=type(x.correct)(fix(x))) for x in rows]
c0=json.load(open(glob.glob(DD+'lock5_analysis/registered/reports/*.json')[0]))['config'];eps=c0['eps']
c={k:v for k,v in c0.items() if v is not None};cc=c['cost'];c['cost']={k:v for k,v in cc.items() if k not in('price_in','price_out','also') and v is not None}
if cc['measure']=='usd': c['cost'].pop('lambda',None)
def tol(rows,nm):
    rows=[x for x in rows if x.model in(c['small'],c['big'])];n=len({x.qid for x in rows})
    def run(e):
        d=copy.deepcopy(c);d['eps']=e;return make_report(rows,meta,config_from_dict(d),input_info={})
    rep=run(eps);v=rep['R1_verdict'];Rb=v['big_only_error'];up=Rb+1.645*(Rb*(1-Rb)/n)**.5
    a=0;k=1
    while k<=60:
        x=k/200;e=eps*(1-x)-x*up
        if e<=0 or run(e)['R1_verdict']['verdict']!='GO': break
        a=x;k+=1
    print(nm,v['verdict'],v['certified_saving']['value'],'big',Rb*n,'tol',a,flush=True)
    s=json.dumps(rep);i=s.find('0.00203');print('p match',s[i-40:i+20] if i>=0 else None)
tol(rows,'sentence');tol(new,'settled');tol(anyw,'anywhere')
