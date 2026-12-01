"""Build the Qwen3.5-2B/9B CAAC-Pool v1 pools (primary grade and legacy grade) from the Day-2a PoolRecord files.
Design: DECISION_qwen_before_run.md. Usage: python qwen_build.py REPO_ROOT IN_DIR OUT_DIR  (writes OUT_DIR/primary and OUT_DIR/legacy)"""
import hashlib, json, sys
from pathlib import Path
ROOT, IN, OUT = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
sys.path.insert(0, f"{ROOT}/src")
from caac.pool.schema import load_pool
from caac.pool_v1.adapters.research_pool import records_to_rows, sha256
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT, VERSION
NAMES = {"qs": "Qwen3.5-2B", "qb": "Qwen3.5-9B"}
CAP = {"math500": 24576, "gsm8k": 8192}      # protocol.lock: MT_M, MT_G
stats = {}
for variant in ("primary", "legacy"):
    for bench in ("math500", "gsm8k"):
        rows, files, nlegacy_none = [], [], 0
        for suf in ("qs", "qb"):
            p = IN / f"{bench}_{suf}.jsonl.gz"
            recs = load_pool(p)
            if variant == "legacy":
                for r in recs.values():
                    for c in [r.greedy] + list(r.samples):
                        if c.correct_legacy is None: nlegacy_none += 1
                        else: c.correct = bool(c.correct_legacy)
            rows += records_to_rows(recs, split="test", model_name=NAMES[suf])
            files.append({"file": p.name, "sha256": sha256(p), "split": "test", "records": len(recs)})
        rows.sort(key=lambda r: (r.model, r.qid, r.draw))
        d = OUT / variant / f"qwen_{bench}"; d.mkdir(parents=True, exist_ok=True)
        write_rows(rows, d / "rows.jsonl.gz")
        meta = {"format": FORMAT, "version": VERSION,
                "source": {"name": "Qwen3.5-2B/9B Day-2a pools (ours)", "url": "", "version_or_sha": ",".join(f["sha256"][:16] for f in files), "files": files},
                "grader": {"kind": "math-verify", "name": ("math-verify 0.9.0 (primary)" if variant == "primary" else "legacy rule-based answers_match (sensitivity)")},
                "answer_equivalence": "math", "answer_keys": True,
                "caps": {"Qwen3.5-2B": CAP[bench], "Qwen3.5-9B": CAP[bench]},
                "notes": f"{variant} grade; TAG v4, H200, vLLM 0.32.0; greedy + 16 samples (2B), greedy + 8 samples (9B); thinking off",
                "adapter": {"name": "research_pool", "draw0": "greedy"}}
        (d / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n")
        stats[f"{variant}/qwen_{bench}"] = {"rows": len(rows), "questions": len({r.qid for r in rows}), "legacy_none": nlegacy_none}
json.dump(stats, open(OUT / "build_stats.json", "w"), indent=1, sort_keys=True); print(json.dumps(stats, indent=1))
