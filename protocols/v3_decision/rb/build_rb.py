import json,sys,hashlib
from pathlib import Path
import pandas as pd
sys.path.insert(0,'/path/to/work/gh/caac/src')
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT,VERSION,Row
SRC='/path/to/work/rb/routerbench/routerbench_0shot.pkl';OUT=Path('/path/to/work/n4/pools')
d=pd.read_pickle(SRC)
mods=[c for c in d.columns if '|' not in c and c not in('sample_id','prompt','eval_name','oracle_model_to_route_to')]
def bench(n):
    if n.startswith('mmlu-'): return 'mmlu'
    return {'grade-school-math':'gsm8k','hellaswag':'hellaswag','arc-challenge':'arc_challenge','winogrande':'winogrande','mbpp':'mbpp'}.get(n)
d['bench']=d.eval_name.map(bench)
sha=hashlib.sha256(open(SRC,'rb').read()).hexdigest()
stats={}
for b,g in d.dropna(subset=['bench']).groupby('bench'):
    ok=all(set(g[m].unique())<= {0.0,1.0} for m in mods)
    if not ok: print('non-binary',b);continue
    rows=[];caps={}
    for m in mods:
        cc=g[m+'|total_cost'];caps[m]=float(cc.max())
    for _,r in g.iterrows():
        for m in mods:
            rows.append(Row(qid=r.sample_id,model=m.split('/')[-1],draw=0,correct=bool(r[m]==1.0),cost_usd=float(r[m+'|total_cost']),group=r.eval_name if b=='mmlu' else None,finish=None))
    rows.sort(key=lambda r:(r.model,r.qid,r.draw))
    dd=OUT/f'rb_{b}';dd.mkdir(parents=True,exist_ok=True);write_rows(rows,dd/'rows.jsonl.gz')
    meta={"format":FORMAT,"version":VERSION,"source":{"name":"RouterBench 0-shot (withmartian/routerbench)","url":"https://huggingface.co/datasets/withmartian/routerbench","version_or_sha":sha[:16]},"grader":{"kind":"other","name":"RouterBench performance (by the source)"},"answer_equivalence":"none","answer_keys":False,"caps":{},"notes":f"k=1; cost_usd=total_cost from the source; no token counts; benchmark {b}","adapter":{"name":"n4a.build_rb","draw0":"the single generation"}}
    (dd/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    stats[b]=dict(questions=int(g.sample_id.nunique()),rows=len(rows))
json.dump(stats,open('/path/to/work/n4/build_stats.json','w'),indent=1);print(stats)
