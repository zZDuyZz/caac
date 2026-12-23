"""Check 2: how much leniency of the grader to the small model the 690 GO of the public map survive.
Usage: PYTHONPATH=src python protocols/v3_decision/label_checks_1222/check2_map.py POOLS_DIR"""
import collections, glob, gzip, json, sys
from pathlib import Path
from caac.pool_v1.audit import rel_quality_go_p, test_order
H = Path(__file__).resolve().parent; pools = sys.argv[1]; EPS, DELTA = .02, .10
R = [json.loads(l) for l in open(H.parent / "s5/map_rel313.jsonl")]
R = sorted((r for r in R if r["verdict"] == "GO" and r["source"] != "monkey"), key=lambda r: r["pool"])
import os
missing = [r["report"] for r in R if not os.path.isdir(f"{pools}/{r['pool']}")]   # raw rows of a pool not at hand
R = [r for r in R if r["report"] not in missing]
cur, T, META, go = None, None, None, []
for r in R:
    if r["pool"] != cur:
        cur = r["pool"]; f = glob.glob(f"{pools}/{cur}/rows.jsonl*")[0]; T = collections.defaultdict(dict); META = json.load(open(f"{pools}/{cur}/meta.json"))
        for l in (gzip.open(f, "rt") if f.endswith("gz") else open(f)):
            x = json.loads(l)
            if x["draw"] == 0: T[x["model"]][x["qid"]] = x
    sm, bg = T[r["small"]], T[r["big"]]; q = sorted(set(sm) & set(bg)); assert len(q) == r["n"], (r["pool"], len(q), r["n"])
    cap = META["caps"][r["small"]]; cuts = {int(round(cap * f)) for f in (.25, .5)} | {2 ** k for k in range(9, 16) if 2 ** k < cap}; level = DELTA / (1 + len(cuts))
    c = r["chosen"].split("_")[2]; cut = None if c == "cutnone" else int(c[3:]); assert cut is None or cut in cuts
    D = []
    for i in q:
        s = sm[i]; served = s.get("finish") != "length" and (cut is None or s["out_tokens"] <= cut)
        D.append(int(not s["correct"]) - int(not bg[i]["correct"]) if served else 0)
    order = test_order(q, "caac-audit-v1", False); Rb = sum(not bg[i]["correct"] for i in q) / len(q); assert abs(Rb - r["big_only_error"]) < 1e-5
    g = dict(config=f"{r['pool']}|{r['small']}|{r['big']}|{r['measure']}", n=len(q), n_policies=1 + len(cuts), delta_hat=sum(D) / len(D), r_big=Rb, pass_a0=rel_quality_go_p(D, EPS, order, level, "fixed_n") <= level)
    for a in (.02, .05, .10): g[f"pass_a{a}"] = rel_quality_go_p(D, EPS * (1 - a) - a * Rb, order, level, "fixed_n") <= level
    go.append(g)
S = {"go_map": len(go) + len(missing), "not_recomputed": missing, "go": len(go), **{k: sum(g[k] for g in go) for k in ("pass_a0", "pass_a0.02", "pass_a0.05", "pass_a0.1")}, "configs": go}
(H / "check2_map.json").write_text(json.dumps(S, indent=1) + "\n"); print({k: v for k, v in S.items() if k != "configs"})
