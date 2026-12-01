"""Convert xRouteBench llmrouter_generic (train+test) into CAAC-Pool v1 pools, one per binary-metric task.
Design: DECISION_xroute_before_run.md. Usage: python xr_build.py IN_DIR OUT_POOLS_DIR REPO_ROOT"""
import hashlib, json, math, sys
from pathlib import Path
import pandas as pd
IN, OUT, ROOT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
sys.path.insert(0, f"{ROOT}/src")
from caac.pool_v1.io import write_rows            # noqa: E402
from caac.pool_v1.schema import Row               # noqa: E402
BIN = {"GSM8K", "MATH", "code_eval", "em_mc"}
tr = pd.read_parquet(IN / "train.parquet"); te = pd.read_parquet(IN / "test.parquet"); ca = pd.read_parquet(IN / "candidates.parquet")
tr["split"] = "train"; te["split"] = "test"
df = pd.concat([tr, te], ignore_index=True)
price = {r.model_name: (r.input_price_per_1m, r.output_price_per_1m) for r in ca.itertuples()}
sha = {n: hashlib.sha256((IN / f"{n}.parquet").read_bytes()).hexdigest() for n in ("train", "test", "candidates")}
stats = {"pools": {}, "excluded_tasks": {}, "files_sha256": sha}
for task, g in df.groupby("task_name"):
    metrics = sorted(set(g["metric"]))
    if not set(metrics) <= BIN:
        stats["excluded_tasks"][task] = {"metrics": metrics, "reason": "metric not binary"}
        continue
    assert set(g["performance"].unique()) <= {0.0, 1.0}, (task, "performance not 0/1")
    order = {"train": 0, "test": 1}
    q = g[["split", "embedding_id", "query"]].drop_duplicates(["split", "embedding_id"]).copy()
    q["o"] = q["split"].map(order); q = q.sort_values(["o", "embedding_id"])
    keep = q.drop_duplicates("query", keep="first")
    dropped = len(q) - len(keep)
    keepset = set(zip(keep["split"], keep["embedding_id"]))
    gg = g[[(s, e) in keepset for s, e in zip(g["split"], g["embedding_id"])]]
    if keep.shape[0] < 100:
        stats["excluded_tasks"][task] = {"reason": "fewer than 100 questions", "questions": int(keep.shape[0])}
        continue
    rows = []
    for r in gg.sort_values(["split", "embedding_id", "model_name"]).itertuples():
        pin, pout = price[r.model_name]
        rows.append(Row(qid=f"{task}:{r.split}:{r.embedding_id}", model=r.model_name, draw=0, correct=bool(r.performance == 1.0),
                        out_tokens=int(r.output_tokens), in_tokens=int(r.input_tokens), finish="unknown",
                        cost_usd=int(r.input_tokens) * pin / 1e6 + int(r.output_tokens) * pout / 1e6))
    caps = {}
    for m, h in gg.groupby("model_name"):
        mx = int(h["output_tokens"].max()); caps[m] = 1 if mx <= 1 else 2 ** math.ceil(math.log2(mx))
    d = OUT / f"xroute_{task}"; d.mkdir(parents=True, exist_ok=True)
    write_rows(rows, d / "rows.jsonl.gz")
    meta = {"format": "caac-pool", "version": "1", "source": {"name": "xRouteBench (ulab-ai)", "url": "https://huggingface.co/datasets/ulab-ai/xRouteBench",
            "version_or_sha": f"train {sha['train'][:12]} test {sha['test'][:12]} candidates {sha['candidates'][:12]}"},
            "grader": {"kind": "other", "name": "xRouteBench evaluator (by the source)"}, "answer_equivalence": "none", "answer_keys": False,
            "caps": caps, "caps_rule": "smallest power of two >= the largest output_tokens of the model on this task (structural)", "prices": {m: list(price[m]) for m in caps},
            "notes": f"k=1; finish unknown; licence not stated on the card; duplicates dropped: {dropped}; metric {metrics}"}
    json.dump(meta, open(d / "meta.json", "w"), indent=1, sort_keys=True)
    stats["pools"][f"xroute_{task}"] = {"questions": int(keep.shape[0]), "models": int(gg["model_name"].nunique()), "rows": len(rows),
        "duplicates_dropped": int(dropped), "metric": metrics, "empty_responses": int((gg["output_tokens"] == 0).sum())}
json.dump(stats, open(OUT / "build_stats.json", "w"), indent=1, sort_keys=True)
print(json.dumps(stats, indent=1))
