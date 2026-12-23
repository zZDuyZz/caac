import os,sys
HERE=os.path.dirname(os.path.abspath(__file__))
REPO=os.path.abspath(os.path.join(HERE,'../../..'))
WORK=os.environ.get('CAAC_WORK',os.path.join(REPO,'work'))
sys.path[:0]=[os.path.join(REPO,'src'),REPO,os.path.join(HERE,'lib')]
import sys;A=sys.argv[1:];
src=open(os.path.join(HERE,'lib','r2grades.py')).read().split("def tol(")[0];exec(src)
def cfg(rep):
    c0=json.load(open(rep))['config'];c={k:v for k,v in c0.items() if v is not None};cc=c['cost'];c['cost']={k:v for k,v in cc.items() if k not in('price_in','price_out','also') and v is not None}
    if cc['measure']=='usd': c['cost'].pop('lambda',None)
    return c
J={'R2':(new,meta,c)}
r1,m1=load(H+'ver/l4re_full/phi_gsm8k');J['R1']=(r1,m1,cfg(DD+'confirm_c_analysis_mv/map_full/reports/phi_gsm8k__Phi-4-mini-instruct__Phi-4__tokens_params.json'))
r3,m3=load(sorted(glob.glob(H+'lock6/open/mmp_mmlupro'))[0]);J['R3']=(r3,m3,cfg(DD+'lock6_analysis/report_main.json'))

rows,m,c1=J[A[0]];rows=[x for x in rows if x.model in(c1['small'],c1['big'])]
for spec in A[1:]:
    k,v=spec.split('=');d=copy.deepcopy(c1);d[k]=float(v)
    r=make_report(rows,m,config_from_dict(d),input_info={})['R1_verdict'];print(A[0],spec,r['verdict'],r['certified_saving']['value'],flush=True)
