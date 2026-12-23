import json, random, sys
from pathlib import Path
sys.path.insert(0, "/path/to/work/gh/caac/src")
from caac.pool.schema import load_pool
from caac.pool_v1.adapters.research_pool import records_to_rows, sha256
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT, VERSION
IN=Path('/path/to/work/plat4/studyb_out/phi'); SEED=20261202; bench='gsm8k'; cap=8192
idx=json.load(open('/path/to/work/plat2/align.json'));kept={f"gsm8k_{i}" for i in idx.values()}
for variant,flt in (('full',None),('plat',kept)):
    recs={s:load_pool(IN/f"{bench}_{s}.jsonl.gz") for s in ("qs","qb")}
    qids=sorted(set(recs['qs'])&set(recs['qb'])); random.Random(SEED).shuffle(qids); half=len(qids)//2
    sel=set(qids[:half])
    if flt is not None: sel&=flt
    rows=[];files=[]
    for s,name in (("qs","Phi-4-mini-instruct"),("qb","Phi-4")):
        sub={q:r for q,r in recs[s].items() if q in sel}
        rows+=records_to_rows(sub,split="test",model_name=name)
        p=IN/f"{bench}_{s}.jsonl.gz";files.append({"file":p.name,"sha256":sha256(p),"split":"test","records":len(sub)})
    rows.sort(key=lambda r:(r.model,r.qid,r.draw))
    d=Path(f'/path/to/work/plat4/{variant}/H1/phi_{bench}');d.mkdir(parents=True,exist_ok=True)
    write_rows(rows,d/"rows.jsonl.gz")
    meta={"format":FORMAT,"version":VERSION,"source":{"name":"Study B phi (ours)","url":"","version_or_sha":",".join(f["sha256"][:16] for f in files),"files":files},"grader":{"kind":"math-verify","name":"math-verify"},"answer_equivalence":"math","answer_keys":True,"caps":{"Phi-4-mini-instruct":cap,"Phi-4":cap},"notes":f"study B H1 {variant}; split seed {SEED}; greedy + 8 samples per model; thinking off","adapter":{"name":"research_pool","draw0":"greedy"}}
    (d/"meta.json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    print(variant,len({r.qid for r in rows}))
