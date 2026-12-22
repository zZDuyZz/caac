"""Independent replay of Lock 6 from the opened pool, without the audit code. Usage: python analyse6.py ZIP_DIR POOL_DIR OUT.json
Counts errors and cost of every policy, and splits the excess error by subject and by question source (descriptive, no test)."""
import sys,json,gzip
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).parent))
import build6 as b
zdir,pool,out=sys.argv[1:4];meta=b.load(zdir)[b.BIG];S=defaultdict(dict);L={}
for l in gzip.open(Path(pool)/'rows.jsonl.gz','rt'):
    r=json.loads(l)
    if r['model']==b.BIG:L[r['qid']]=r
    else:S[r['qid']][r['draw']]=r
def vote(R,k,need):
    """plurality letter of the first k draws if at least `need` draws give it (earliest draw breaks ties), else None"""
    c=Counter(R[d]['answer_key'] for d in range(k) if R[d].get('answer_key'))
    if not c:return None
    top=max(c.values());a=next(R[d]['answer_key'] for d in range(k) if c.get(R[d].get('answer_key'))==top)
    return next(R[d] for d in range(k) if R[d].get('answer_key')==a) if top>=need else None
P={'first alone':lambda R:R[0],'2 agree':lambda R:vote(R,2,2),'2 of 3':lambda R:vote(R,3,2),'3 agree':lambda R:vote(R,3,3)};K={'first alone':1,'2 agree':2,'2 of 3':3,'3 agree':3}
n=len(L);big=sum(r['cost_usd'] for r in L.values());eb=sum(not r['correct'] for r in L.values());res={'n':n,'big_errors':eb,'big_missing_letter':sum(not r.get('answer_key') for r in L.values()),'policies':{}}
for name,f in P.items():
    e=c=0;served=h=w=0;cat=defaultdict(lambda:[0,0]);src=defaultdict(lambda:[0,0]);miss=0
    for q,R in S.items():
        a=f(R);B=L[q];m=meta[int(q[4:])];c+=sum(R[d]['cost_usd'] for d in range(K[name]))
        if a is None:d_=0;e+=not B['correct'];c+=B['cost_usd']
        else:
            served+=1;d_=int(not a['correct'])-int(not B['correct']);e+=not a['correct'];h+=d_==1;w+=d_==-1;miss+=(d_==-1 and not B.get('answer_key'))
        o='original MMLU' if (m['src'] or '').startswith('ori_mmlu') else 'new'
        for t,k in((cat,m['category']),(src,o)):t[k][0]+=1;t[k][1]+=d_
    res['policies'][name]={'errors':e,'excess_pts':round(100*(e-eb)/n,2),'served':round(served/n,3),'saving':round(1-c/big,3),'only_policy_wrong':h,'only_big_wrong':w,'of_which_big_gave_no_letter':miss,
        'by_subject':{k:[v[0],round(100*v[1]/v[0],2)] for k,v in sorted(cat.items())},'by_source':{k:[v[0],round(100*v[1]/v[0],2)] for k,v in src.items()}}
Path(out).write_text(json.dumps(res,indent=1));print(json.dumps(res,indent=1))
