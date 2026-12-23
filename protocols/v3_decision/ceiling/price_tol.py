import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
import sys
src=open(os.path.join(HERE,'lib','r2grades.py')).read().split("def tol(")[0]
exec(src)
def cfg(rep):
    c0=json.load(open(rep))['config'];c={k:v for k,v in c0.items() if v is not None};cc=c['cost'];c['cost']={k:v for k,v in cc.items() if k not in('price_in','price_out','also') and v is not None}
    if cc['measure']=='usd': c['cost'].pop('lambda',None)
    return c
r3,m3=load(sorted(glob.glob(H+'lock6/open/mmp_mmlupro'))[0])
J={'R2':(new,meta,c),'R3':(r3,m3,cfg(DD+'lock6_analysis/report_main.json'))}
nm=sys.argv[1];rows,m,c1=J[nm];rows=[x for x in rows if x.model in(c1['small'],c1['big'])]
import dataclasses
def run(k):
    rr=[dataclasses.replace(x,cost_usd=x.cost_usd*k) if x.model==c1['small'] else x for x in rows]
    try:
        d=copy.deepcopy(c1);cb=d['cost']['c_max_big'];d['cost']['c_max']=cb+k*(d['cost']['c_max']-cb)
        v=make_report(rr,m,config_from_dict(d),input_info={})['R1_verdict'];return v['verdict'],v['certified_saving']['value']
    except Exception as e: return 'ERR '+str(e)[:120],None
print(nm,'k=1',run(1),flush=True)
for k in map(float,sys.argv[2:]): print(nm,'k=',k,run(k),flush=True)
