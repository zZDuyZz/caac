"""G6 summary. Usage: python g6_analyze.py g6_runs.jsonl OUT.json"""
import json, sys, collections
from scipy.stats import beta
inp, outp = sys.argv[1:3]
rows = [json.loads(l) for l in open(inp, encoding="utf-8")]


def cp(k, n):
    if n == 0:
        return None
    return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]


def band(z):
    return "(-inf,-1]" if z <= -1 else "(-1,1)" if z < 1 else "[1,3)" if z < 3 else "[3,inf)"


out = {"configs": len(rows), "claim_true_configs": sum(r["claim_true"] for r in rows)}
for sz in ("250", "500", "both"):
    c = collections.Counter(); eb = collections.defaultdict(lambda: [0, 0]); gb = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        for o in r["runs"]:
            if sz != "both" and str(o["n0"]) != sz:
                continue
            v = o["pilot"]["verdict"]; c["runs"] += 1; c[v] += 1
            if not r["claim_true"]:
                c["runs_claim_false"] += 1
            if v == "GO":
                c["wrong_go"] += o["wrong"]
                gb[band(o["margin_n0"])][0] += 1; gb[band(o["margin_n0"])][1] += o["wrong"]
            elif v == "NO-GO":
                c["wrong_nogo"] += o["wrong"]
            elif "ext" in o:
                if o["ext"]["kind"] == "beyond_cap":
                    c["beyond_cap"] += 1
                else:
                    c["ext_run"] += 1; e = o["ext"]
                    c["ext_go"] += e["verdict"] == "GO"; c["ext_wrong"] += e["wrong"]
                    b = band(e["margin_Q"]); eb[b][0] += 1; eb[b][1] += e["verdict"] == "GO"
            else:
                c["unreach"] += 1; c["unreach_claim_true"] += o["unreach_claim_true"]
    out[sz] = dict(c)
    out[sz]["wrong_go_cp"] = cp(c["wrong_go"], c["GO"]); out[sz]["wrong_go_per_false_run_cp"] = cp(c["wrong_go"], c["runs_claim_false"])
    out[sz]["ext_go_rate"] = c["ext_go"] / c["ext_run"] if c["ext_run"] else None
    out[sz]["ext_go_cp"] = cp(c["ext_go"], c["ext_run"])
    out[sz]["ext_by_true_margin_at_Q"] = {b: {"runs": v[0], "go": v[1], "rate": v[1] / v[0] if v[0] else None, "cp": cp(v[1], v[0])} for b, v in sorted(eb.items())}
    out[sz]["go_by_true_margin_at_n0"] = {b: {"go": v[0], "wrong": v[1]} for b, v in sorted(gb.items())}
json.dump(out, open(outp, "w"), indent=1)
print(json.dumps(out, indent=1)[:3500])
