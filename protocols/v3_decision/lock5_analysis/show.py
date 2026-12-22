import json,sys
o=sys.argv[1]
def f(x):
    if isinstance(x,list) and x and isinstance(x[0],dict) and 'p_risk_go' in x[0]:return x
    for v in (x.values() if isinstance(x,dict) else x if isinstance(x,list) else []):
        r=f(v)
        if r:return r
for l in open(o+'/map.jsonl'):
    r=json.loads(l);print({k:r[k] for k in('small','big','n','verdict','naive_go','cost_bound_ratio','excluded_reason','lock_status')});d=json.load(open(o+'/reports/'+r['report']))
    print(d['R1_verdict'].get('certified_saving',{}).get('value'))
    for p in f(d):print(p['policy'],p['errors'],p['big_errors'],p['delta_hat'],p['saving'],p['p_risk_go'],p['p_saving_go'],p['p_risk_above'])
