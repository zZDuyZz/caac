import gzip,json,ast,re,difflib
import pandas as pd
D=pd.read_parquet('/path/to/work/hf_data/gsm8k-platinum/main/test-00000-of-00001.parquet')
pg=[a.split('####')[-1].strip().replace(',','') for a in D.answer]
def load(f): return [json.loads(l) for l in gzip.open(f,'rt')]
def g(r):
    x=r['greedy']; return x if isinstance(x,dict) else ast.literal_eval(x)
def num(s):
    try: return float(str(s).replace(',','').replace('$','').strip())
    except: return None
P={'q9':load('gsm8k_qb.jsonl.gz'),'q2':load('gsm8k_qs.jsonl.gz'),'p14':load('studyb_out/phi/gsm8k_qb.jsonl.gz'),'p4':load('studyb_out/phi/gsm8k_qs.jsonl.gz')}
gold=[r['gold'] for r in P['q9']]
assert all(gold==[r['gold'] for r in P[k]] for k in P)
print('gold equal across pools')
sm=difflib.SequenceMatcher(None,[num(x) for x in gold],[num(x) for x in pg],autojunk=False)
m=sm.get_matching_blocks();matched=sum(b.size for b in m);print('matched',matched,'of',len(pg))
idx={}
for b in m:
    for k in range(b.size): idx[b.b+k]=b.a+k
print('platinum rows aligned',len(idx))
json.dump({str(k):v for k,v in idx.items()},open('align.json','w'))
kept=set(idx.values())
out={}
for k,Pl in P.items():
    c=[bool(g(r)['correct']) for r in Pl]
    e_all=100*(1-sum(c)/len(c)); e_kept=100*(1-sum(c[i] for i in kept)/len(kept))
    rem=[i for i in range(len(c)) if i not in kept]; e_rem=100*(1-sum(c[i] for i in rem)/len(rem))
    out[k]=dict(err_all=round(e_all,4),err_kept=round(e_kept,4),err_removed=round(e_rem,4),n_removed=len(rem))
    print(k,out[k])
json.dump(out,open('plat_summary.json','w'),indent=1)
