"""Study B: build CAAC-Pool v1 pools for the audit half H1 and the validation half H2 from generated PoolRecord files.
Usage: python build_b.py REPO_ROOT IN_DIR OUT_DIR PAIRNAME SMALL_NAME BIG_NAME  (IN_DIR holds {gsm8k,math500,arc_challenge}_{qs,qb}.jsonl.gz)
Split: questions sorted by id, shuffled by random.Random(20261202), first half = H1 (audit), second half = H2 (validation)."""
import json, random, sys
from pathlib import Path
ROOT, IN, OUT, PAIR, SMALL, BIG = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
sys.path.insert(0, f"{ROOT}/src")
from caac.pool.schema import load_pool
from caac.pool_v1.adapters.research_pool import records_to_rows, sha256
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT, VERSION
CAP = {"gsm8k": 8192, "math500": 16384, "arc_challenge": 2048}
SEED = 20261202
stats = {}
for bench, cap in CAP.items():
    recs = {s: load_pool(IN / f"{bench}_{s}.jsonl.gz") for s in ("qs", "qb")}
    qids = sorted(set(recs["qs"]) & set(recs["qb"]))
    random.Random(SEED).shuffle(qids)
    half = len(qids) // 2
    for tag, sel in (("H1", set(qids[:half])), ("H2", set(qids[half:]))):
        rows, files = [], []
        for s, name in (("qs", SMALL), ("qb", BIG)):
            sub = {q: r for q, r in recs[s].items() if q in sel}
            rows += records_to_rows(sub, split="test", model_name=name)
            p = IN / f"{bench}_{s}.jsonl.gz"
            files.append({"file": p.name, "sha256": sha256(p), "split": "test", "records": len(sub)})
        rows.sort(key=lambda r: (r.model, r.qid, r.draw))
        d = OUT / tag / f"{PAIR}_{bench}"; d.mkdir(parents=True, exist_ok=True)
        write_rows(rows, d / "rows.jsonl.gz")
        grader = "exact-letter" if bench == "arc_challenge" else "math-verify"
        meta = {"format": FORMAT, "version": VERSION,
                "source": {"name": f"Study B {PAIR} (ours)", "url": "", "version_or_sha": ",".join(f["sha256"][:16] for f in files), "files": files},
                "grader": {"kind": grader, "name": grader}, "answer_equivalence": "exact" if bench == "arc_challenge" else "math",
                "answer_keys": True, "caps": {SMALL: cap, BIG: cap},
                "notes": f"study B {tag}; split seed {SEED}; greedy + 8 samples per model; thinking off",
                "adapter": {"name": "research_pool", "draw0": "greedy"}}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        stats[f"{tag}/{PAIR}_{bench}"] = {"rows": len(rows), "questions": len({r.qid for r in rows})}
json.dump(stats, open(OUT / f"build_stats_{PAIR}.json", "w"), indent=1, sort_keys=True); print(json.dumps(stats, indent=1))
