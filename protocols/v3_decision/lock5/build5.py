"""Lock 5 pool: RouterBench 0-shot GSM8K (7,450 GSM8K-train questions).
Usage: python build5.py ROUTERBENCH_0SHOT.pkl GSM8K_train.jsonl OUT_DIR --dry | --open
--dry writes SYNTHETIC labels (seeded coin flips) and never reads a gold answer. --open reads the gold answers; run it only after the tag
lock5-freeze is public. The source's own score column is never read."""
import sys,json,re,random,hashlib
from pathlib import Path
import pandas as pd
sys.path.insert(0,'src');sys.path.insert(0,str(Path(__file__).parent))
from parse5 import answer,text
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT,VERSION,Row
pkl,gs,out,mode=sys.argv[1:5];assert mode in('--dry','--open')
DUO=['gpt-3.5-turbo-1106','claude-instant-v1'];BIGS=['gpt-4-1106-preview'];ALL=DUO+BIGS
ws=lambda s:re.sub(r'\s+',' ',s).strip()
g=pd.read_pickle(pkl);g=g[g.eval_name=='grade-school-math'][['sample_id','prompt']+[m+c for m in ALL for c in('|model_response','|total_cost')]]
Q={}
for l in open(gs,encoding='utf-8'):
    r=json.loads(l);Q[ws(r['question'])]=r['answer'] if mode=='--open' else None
rng=random.Random(5);rows=[];miss=0;seen=set()
def gold(p):
    t=ws(text(p).split('Answer: 9')[-1]);return t if t in Q else None
for r in g.to_dict('records'):
    q=gold(r['prompt'])
    if q is None or q in seen:miss+=1;continue
    seen.add(q);qid='rbgsm_'+hashlib.sha256(q.encode()).hexdigest()[:16]
    if mode=='--open':G=float(Q[q].split('####')[-1].replace(',','').replace('$','').strip())
    for name,ms in [('cheap-duo',DUO)]+[(b,[b]) for b in BIGS]:
        for d,m in enumerate(ms):
            a=answer(r[m+'|model_response']);ok=(a is not None and abs(float(a)-G)<1e-6) if mode=='--open' else rng.random()<.8
            c=int(round(float(r[m+'|total_cost'])*1e8))
            rows.append(Row(qid=qid,model=name,draw=d,correct=bool(ok),answer_key=a,cost_usd=float(r[m+'|total_cost']),out_tokens=c,in_tokens=0))
rows.sort(key=lambda r:(r.model,r.qid,r.draw))
# hard caps in 1e-8 USD, fixed in PREREGISTRATION_LOCK5.md before any gold answer was read: 0.01 USD for the two cheap calls together, 0.03 for one large call
caps={'cheap-duo':1_000_000,'gpt-4-1106-preview':3_000_000}
from collections import defaultdict
part=defaultdict(int)
for r in rows:part[(r.model,r.qid)]+=r.out_tokens
assert all(v<=caps[m] for (m,_),v in part.items())
d=Path(out)/'rbg_gsm8k';d.mkdir(parents=True,exist_ok=True);write_rows(rows,d/'rows.jsonl.gz')
sha=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest()
meta={"format":FORMAT,"version":VERSION,"source":{"name":"RouterBench 0-shot GSM8K, regraded","url":"https://huggingface.co/datasets/withmartian/routerbench","version_or_sha":sha(pkl)[:16]},
"grader":{"kind":"exact","name":"last number equals the GSM8K reference"},"answer_equivalence":"exact","answer_keys":True,"caps":caps,
"notes":f"Lock 5 {mode[2:]}; cheap-duo draw 0 = gpt-3.5-turbo-1106, draw 1 = claude-instant-v1; out_tokens = round(cost_usd*1e8)","adapter":{"name":"lock5.build5","draw0":"gpt-3.5-turbo-1106"}}
(d/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n')
print(json.dumps({'mode':mode,'questions':len({r.qid for r in rows}),'dropped (no exact match or duplicate)':miss,'rows':len(rows)}))
