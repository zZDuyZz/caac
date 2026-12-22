"""Lock 4: build the CAAC-Pool v1 pool (all 2,000 questions, no split) from the two generated PoolRecord files.
Usage: python build_lock4.py REPO_ROOT IN_DIR OUT_DIR [N_PREFIX]   (N_PREFIX: keep only the first N questions of the seeded order, for the n-curve)"""
import json, random, sys
from pathlib import Path
ROOT, IN, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]); NP = int(sys.argv[4]) if len(sys.argv) > 4 else None
sys.path.insert(0, f"{ROOT}/src")
from caac.pool.schema import load_pool
from caac.pool_v1.adapters.research_pool import records_to_rows, sha256
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT, VERSION
SMALL, BIG, CAP, SEED = "Phi-4-mini-instruct", "Phi-4", 8192, 20261221
recs = {s: load_pool(IN / f"gsm8k_train_{s}.jsonl.gz") for s in ("qs", "qb")}
qids = sorted(set(recs["qs"]) & set(recs["qb"]), key=lambda q: int(q.rsplit("_", 1)[1]))
assert len(qids) == 2000, len(qids)
random.Random(SEED).shuffle(qids)            # seeded order; prefixes give the n-curve
if NP: qids = qids[:NP]
sel = set(qids); rows, files = [], []
for s, name in (("qs", SMALL), ("qb", BIG)):
    sub = {q: r for q, r in recs[s].items() if q in sel}
    rows += records_to_rows(sub, split="test", model_name=name)
    p = IN / f"gsm8k_train_{s}.jsonl.gz"
    files.append({"file": p.name, "sha256": sha256(p), "split": "test", "records": len(sub)})
rows.sort(key=lambda r: (r.model, r.qid, r.draw))
d = OUT / "phi_gsm8k"; d.mkdir(parents=True, exist_ok=True)
write_rows(rows, d / "rows.jsonl.gz")
meta = {"format": FORMAT, "version": VERSION,
        "source": {"name": "Lock 4 phi (ours)", "url": "", "version_or_sha": ",".join(f["sha256"][:16] for f in files), "files": files},
        "grader": {"kind": "math-verify", "name": "math-verify"}, "answer_equivalence": "math",
        "answer_keys": True, "caps": {SMALL: CAP, BIG: CAP},
        "notes": f"lock4; GSM8K-train 2000 fixed questions; order seed {SEED}; greedy + 8 samples per model; thinking off",
        "adapter": {"name": "research_pool", "draw0": "greedy"}}
(d / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
print(json.dumps({"rows": len(rows), "questions": len({r.qid for r in rows})}))
