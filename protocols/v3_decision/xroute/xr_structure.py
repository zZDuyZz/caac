"""xRouteBench structure check (before any design is written). No per-model correctness is printed:
only schema, counts, metric names, the set of performance values per metric, token and price ranges."""
import pandas as pd, sys
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30); pd.set_option("display.max_rows", 200)
te = pd.read_parquet("in/test.parquet"); tr = pd.read_parquet("in/train.parquet"); ca = pd.read_parquet("in/candidates.parquet")
out = []
def p(*a): out.append(" ".join(str(x) for x in a))
p("candidates", ca.shape); p(ca[["model_name", "size", "input_price_per_1m", "output_price_per_1m", "service"]].to_string())
for nm, d in (("train", tr), ("test", te)):
    p(f"\n== {nm}: rows {len(d)}, columns {list(d.columns)}")
    d["qid"] = d["task_name"] + "|" + d["task_id"].astype(str)
    p("queries", d["qid"].nunique(), "models", d["model_name"].nunique())
    per = d.groupby("qid")["model_name"].nunique()
    p("models per query: min", per.min(), "max", per.max(), "share complete", round((per == per.max()).mean(), 4))
    p("duplicate (qid, model):", int(d.duplicated(["qid", "model_name"]).sum()))
    t = d.groupby("task_name").agg(queries=("qid", "nunique"), metric=("metric", lambda s: ",".join(sorted(set(s)))))
    p(t.to_string())
    p("performance values by metric (value counts, all models pooled):")
    for m, g in d.groupby("metric"):
        vc = g["performance"].round(4).value_counts().sort_index()
        p(f"  {m}: n_values {len(vc)}", dict(list(vc.items())[:8]), "" if len(vc) <= 8 else "...")
    for c in ("input_tokens", "output_tokens", "token_num", "response_time"):
        p(f"{c}: min {d[c].min()} max {d[c].max()} zero {int((d[c] == 0).sum())} null {int(d[c].isna().sum())}")
    p("token_num == in+out:", round(float((d["token_num"] == d["input_tokens"] + d["output_tokens"]).mean()), 4))
    p("null response:", int(d["response"].isna().sum()), "empty response:", int((d["response"] == "").sum()))
    p("models not in candidates:", sorted(set(d["model_name"]) - set(ca["model_name"])))
tq = set(tr["task_name"] + "|" + tr["task_id"].astype(str)); sq = set(te["task_name"] + "|" + te["task_id"].astype(str))
p("\nquery ids in both train and test:", len(tq & sq))
open("structure.txt", "w").write("\n".join(out) + "\n"); print("\n".join(out))
