"""G1 summary. Usage: python g1_analyze.py g1_w1.json g1_real_b12.json OUT.json"""
import json, sys
from scipy.stats import beta
w, b12, outp = sys.argv[1:4]
d = json.load(open(w)); r = json.load(open(b12))


def cp(k, n):
    return [float(beta.ppf(.025, k, n - k + 1)) if k else 0.0, float(beta.ppf(.975, k + 1, n - k)) if k < n else 1.0]


A = []
for kap, m in d["grid"]:
    cs = [c for c in d["cells"] if c["kappa"] == kap and c["m"] == m]
    for v in d["modes"]:
        worst = max(cs, key=lambda c: c[v]["false_go"])
        fls = [c for c in cs if not c["claim_true"]]; tr = [c for c in cs if c["claim_true"]]
        A.append({"kappa": kap, "m": m, "deff": 1 + (m - 1) * kap, "mode": v,
                  "icc_D_achieved": sum(c["icc_D"] for c in cs) / len(cs),
                  "max_false_go": worst[v]["false_go"] / worst["reps"], "max_cell": [worst["scenario"], worst["n"]],
                  "max_cp95": cp(worst[v]["false_go"], worst["reps"]),
                  "cells_above_delta": sum(c[v]["false_go"] / c["reps"] > 0.10 for c in cs), "cells": len(cs),
                  "pooled_false_go_claim_false": sum(c[v]["false_go"] for c in fls) / sum(c["reps"] for c in fls),
                  "power_claim_true": sum(c[v]["correct_go"] for c in tr) / sum(c["reps"] for c in tr)})
B = {"configs": len(r), "verdict_equals_map": sum(x["verdict"] == x["map_verdict"] for x in r), "by_config": []}
for x in r:
    P = x["policies"]
    row = {"config": x["config"], "verdict": x["verdict"], "max_deff_D": max(p["deff_D"] for p in P.values()),
           "max_icc_D": max(p["icc_D"] for p in P.values()), "m0": next(iter(P.values()))["m0"]}
    if x["verdict"] == "GO":
        c = P[x["chosen"]]; per = x["per_subject"]
        row.update({"chosen": x["chosen"], "chosen_icc_D": c["icc_D"], "chosen_deff_D": c["deff_D"],
                    "chosen_icc_d": c["icc_d"], "chosen_deff_d": c["deff_d"],
                    "subjects_quality_fail_point": sum(p["delta_hat"] > 0.02 for p in per.values()),
                    "subjects_quality_fail_2se": sum(p["delta_hat"] - 0.02 > 2 * p["se_delta"] for p in per.values()),
                    "subjects_saving_fail_point": sum((p["saving"] or 0) < 0.20 for p in per.values()),
                    "subjects_saving_fail_2se": sum(-p["d_mean"] > 2 * p["se_d"] for p in per.values()),
                    "min_subject_saving": min((p["saving"], g) for g, p in per.items())})
    B["by_config"].append(row)
json.dump({"A_clustered_worlds": A, "B_lurume_mmlu_pro": B}, open(outp, "w"), indent=1)
for a in A:
    print(a["kappa"], a["m"], round(a["deff"], 2), a["mode"], round(a["max_false_go"], 3), a["cells_above_delta"])
