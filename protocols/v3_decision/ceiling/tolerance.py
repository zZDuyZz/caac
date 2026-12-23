import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
from uni import *
from caac.pool_v1.config import config_from_dict
from caac.pool_v1.report import make_report
import copy,glob
H=WORK+'/';DD=R+'/protocols/v3_decision/'
J=[('R1',H+'ver/l4re_full/phi_gsm8k',DD+'confirm_c_analysis_mv/map_full/reports/phi_gsm8k__Phi-4-mini-instruct__Phi-4__tokens_params.json'),
   ('R2 registered',H+'lock5/open/rbg_gsm8k',glob.glob(DD+'lock5_analysis/registered/reports/*.json')[0]),
   ('R2 fair',H+'lock5/re_anyw/rbg_gsm8k',glob.glob(DD+'lock5_analysis/registered/reports/*.json')[0]),
   ('R3',sorted(glob.glob(H+'lock6/open/mmp_mmlupro'))[0],DD+'lock6_analysis/report_main.json')]
res={}
for nm,pool,rep in J:
    c0=json.load(open(rep))['config'];rows,_,meta,_=load_pool_v1(Path(pool));eps=c0['eps']
    c={k:v for k,v in c0.items() if v is not None};cc=c['cost'];c['cost']={k:v for k,v in cc.items() if k not in('price_in','price_out','also') and v is not None}
    if cc['measure']=='usd': c['cost'].pop('lambda',None)
    rows=[x for x in rows if x.model in(c['small'],c['big'])];n=len({x.qid for x in rows})
    def run(e):
        d=copy.deepcopy(c);d['eps']=e;return make_report(rows,meta,config_from_dict(d),input_info={})['R1_verdict']
    v=run(eps);Rb=v['big_only_error'];up=Rb+1.645*(Rb*(1-Rb)/n)**.5
    a=0;k=1
    while k<=60:
        x=k/200;e=eps*(1-x)-x*up
        if e<=0 or run(e)['verdict']!='GO': break
        a=x;k+=1
    res[nm]=dict(verdict=v['verdict'],s_star=v['certified_saving']['value'],n=n,big_error=Rb,big_error_upper=up,tolerated_leniency=a);print(nm,res[nm],flush=True)
json.dump(res,open('tolerance.json','w'),indent=1)
