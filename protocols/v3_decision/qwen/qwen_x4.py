"""X4 (descriptive, CPU): token-tail statistics of the Qwen pools. Usage: python3 qwen_x4.py POOLS_DIR OUT_JSON"""
import gzip, json, sys, statistics as st
from collections import defaultdict
pools, out = sys.argv[1], sys.argv[2]
def q(xs, p):
    xs = sorted(xs); i = (len(xs)-1)*p; lo = int(i); hi = min(lo+1, len(xs)-1)
    return xs[lo] + (xs[hi]-xs[lo])*(i-lo)
res = {}
for pool in ["qwen_math500", "qwen_gsm8k"]:
    d = defaultdict(lambda: {"greedy": [], "all": [], "trunc_tok": 0, "tot_tok": 0, "n_all": 0, "n_trunc": 0})
    for line in gzip.open(f"{pools}/{pool}/rows.jsonl.gz", "rt"):
        r = json.loads(line); m = r["model"]; t = r["out_tokens"]
        x = d[m]
        if r["draw"] == 0: x["greedy"].append(t)
        x["all"].append(t); x["tot_tok"] += t; x["n_all"] += 1
        if r["finish"] == "length": x["trunc_tok"] += t; x["n_trunc"] += 1
    for m, x in d.items():
        g = x["greedy"]; a = x["all"]
        res[f"{pool}|{m}"] = {
            "n_questions": len(g), "greedy_median": q(g, .5), "greedy_mean": st.mean(g),
            "greedy_p99_over_median": q(g, .99)/q(g, .5), "greedy_max_over_median": max(g)/q(g, .5),
            "all_draws_n": x["n_all"], "all_median": q(a, .5), "all_p99_over_median": q(a, .99)/q(a, .5),
            "all_max_over_median": max(a)/q(a, .5), "share_tokens_in_truncated": x["trunc_tok"]/x["tot_tok"],
            "share_generations_truncated": x["n_trunc"]/x["n_all"]}
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
for k, v in sorted(res.items()): print(k, {a: round(b, 4) for a, b in v.items()})
