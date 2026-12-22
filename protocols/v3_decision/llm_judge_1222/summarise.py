"""Counts of the exploratory audit of the LLM-judged pools and the second step of DECISION_llm_judge_before_run.md.
Usage: PYTHONPATH=src python protocols/v3_decision/llm_judge_1222/summarise.py POOLS_DIR CROSSMAP_OUT OUT.json"""
import collections, glob, gzip, json, sys
from pathlib import Path
from caac.pool_v1.audit import rel_quality_go_p, test_order
pools, out, dst = sys.argv[1:]
EPS, DELTA = .02, .10
R = [json.loads(l) for l in open(f"{out}/map.jsonl")]
run = [r for r in R if r["verdict"] != "NOT RUN"]
rows, S = {}, {"configurations": len(run), "not_run": len(R) - len(run), "not_run_big": sorted({r["big"] for r in R if r["verdict"] == "NOT RUN"})}
S["verdicts"] = dict(collections.Counter(r["verdict"] for r in run))
S["by_pool"] = {p: dict(collections.Counter(r["verdict"] for r in run if r["pool"] == p)) for p in sorted({r["pool"] for r in run})}
S["naive_go"] = sum(bool(r["naive_go"]) for r in run)
S["naive_go_confirmed"] = sum(bool(r["naive_go"]) and r["verdict"] == "GO" for r in run)
def load(p):
    if p not in rows:
        f = glob.glob(f"{pools}/{p}/rows.jsonl*")[0]
        t = collections.defaultdict(dict)
        for l in (gzip.open(f, "rt") if f.endswith("gz") else open(f)):
            r = json.loads(l); t[r["model"]][r["qid"]] = r
        rows[p] = t
    return rows[p]
go, bad = [], 0
for r in run:
    if r["verdict"] != "GO": continue
    rep = json.load(open(f"{out}/reports/{r['report']}")); pol = {q["policy"]: q for q in rep["R2_estimates"]["all_policies"]}
    level = DELTA / len(pol); T = load(r["pool"]); sm, bg = T[r["small"]], T[r["big"]]
    q = sorted(set(sm) & set(bg)); c = r["chosen"].split("_")[2]; cut = None if c == "cutnone" else int(c[3:])
    D = []
    for i in q:
        a = sm[i]; served = a["finish"] != "length" and (cut is None or a["out_tokens"] <= cut)
        D.append((int(not a["correct"]) - int(not bg[i]["correct"])) if served else 0)
    order = test_order(q, "caac-audit-v1", False); p0 = rel_quality_go_p(D, EPS, order, level, "fixed_n"); want = pol[r["chosen"]]["p_risk_go"]
    bad += abs(p0 - want) > 1e-3 * max(want, 1e-12)
    Rb = sum(not bg[i]["correct"] for i in q) / len(q)
    rec = {"report": r["report"], "delta_hat": sum(D) / len(D), "small_alone_delta_hat": pol["k1_tau1_cutnone_escalate"]["delta_hat"], "r_big": Rb}
    for a in (.02, .05, .10):
        e = EPS * (1 - a) - a * Rb
        rec[f"pass_a{a}"] = rel_quality_go_p(D, e, order, level, "fixed_n") <= level
    go.append(rec)
S["replay_mismatches"] = bad
S["go_small_alone_more_accurate"] = sum(g["small_alone_delta_hat"] < 0 for g in go)
S["go_small_alone_worse_than_eps"] = sum(g["small_alone_delta_hat"] > EPS for g in go)
for a in (.02, .05, .10): S[f"go_pass_a{a}"] = sum(g[f"pass_a{a}"] for g in go)
S["go"] = go
Path(dst).write_text(json.dumps(S, indent=1) + "\n")
print(json.dumps({k: v for k, v in S.items() if k != "go"}, indent=1))
