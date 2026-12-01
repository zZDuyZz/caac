"""Analysis of R4-DEV/CONFIRM exactly as in DECISION_r4c_before_run.md (23ceb6a9...)."""
import json, sys, statistics, hashlib
from scipy.stats import beta
RUNS, OUT = sys.argv[1], sys.argv[2]
CAP = 20_000
CANDS = ["V0", "J", "JS05", "JS10"]
def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return round(float(lo), 4), round(float(hi), 4)
recs = [json.loads(l) for l in open(RUNS, encoding="utf-8")]
inc = [(r, o) for r in recs for o in r["runs"] if o["verdict"] == "INCONCLUSIVE"]
pil = [o for r in recs for o in r["runs"]]
out = {"input_sha256": hashlib.sha256(open(RUNS, "rb").read()).hexdigest(), "configs": len(recs),
       "pilots": len(pil), "pilot_GO": sum(o["verdict"] == "GO" for o in pil),
       "pilot_NOGO": sum(o["verdict"] == "NO-GO" for o in pil), "pilot_INC": len(inc),
       "pilot_wrong": sum(bool(o.get("wrong")) for o in pil if o["verdict"] != "INCONCLUSIVE"), "cands": {}}
for v in CANDS:
    reach = [(r, o) for r, o in inc if o["Q"].get(v) is not None and o["Q"][v] <= CAP]
    beyond = sum(1 for r, o in inc if o["Q"].get(v) is not None and o["Q"][v] > CAP)
    none = sum(1 for r, o in inc if o["Q"].get(v) is None)
    go = sum(o["ext"][v]["verdict"] == "GO" for r, o in reach)
    wgo = sum(o["ext"][v]["verdict"] == "GO" and o["ext"][v]["wrong"] for r, o in reach)
    wng = sum(o["ext"][v]["verdict"] == "NO-GO" and o["ext"][v]["wrong"] for r, o in reach)
    Qs = [o["Q"][v] for r, o in reach]
    by_n0 = {n0: (sum(o["ext"][v]["verdict"] == "GO" for r, o in reach if o["n0"] == n0),
                  sum(1 for r, o in reach if o["n0"] == n0)) for n0 in (250, 500)}
    bands = {}
    for name, f in (("ge3", lambda m: m >= 3), ("1to3", lambda m: 1 <= m < 3), ("m1to1", lambda m: -1 < m < 1),
                    ("le_m1", lambda m: m <= -1)):
        sel = [(r, o) for r, o in reach if o["ext"][v].get("margin_Q") is not None and f(o["ext"][v]["margin_Q"])]
        bands[name] = (sum(o["ext"][v]["verdict"] == "GO" for r, o in sel), len(sel))
    claim_true_reach = [(r, o) for r, o in reach if r["claim_true"]]
    out["cands"][v] = {"reachable": len(reach), "beyond_cap": beyond, "unreachable": none,
                       "share_unreachable_or_beyond": round((beyond + none) / len(inc), 4) if inc else None,
                       "ext_GO": go, "share": round(go / len(reach), 4) if reach else None,
                       "share_cp95": cp(go, len(reach)) if reach else None,
                       "median_Q": statistics.median(Qs) if Qs else None,
                       "ext_wrong_GO": wgo, "ext_wrong_NOGO": wng, "by_n0": by_n0, "by_margin_sd": bands,
                       "claim_true_among_reachable": len(claim_true_reach),
                       "GO_when_claim_true": sum(o["ext"][v]["verdict"] == "GO" for r, o in claim_true_reach)}
ok = [v for v in CANDS if out["cands"][v]["share"] is not None and out["cands"][v]["share"] >= 0.80]
if ok:
    choice = min(ok, key=lambda v: (out["cands"][v]["median_Q"], CANDS.index(v)))
    rule = "smallest median Q among share >= 0.80"
else:
    choice = max(CANDS, key=lambda v: (out["cands"][v]["share"] or -1, -CANDS.index(v)))
    rule = "none reaches 0.80: highest share"
out["choice"], out["choice_rule"] = choice, rule
q0 = out["cands"]["V0"]["median_Q"]
out["median_Q_ratio_to_V0"] = {v: round(out["cands"][v]["median_Q"] / q0, 3) for v in CANDS if out["cands"][v]["median_Q"]}
json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
print(json.dumps(out, indent=1, sort_keys=True))
