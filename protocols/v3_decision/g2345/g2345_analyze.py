"""Analysis of G2-G5 as declared in DECISION_g2345_before_run.md (72b8710e) + ADDENDUM (0af3a585)."""
import json, sys, hashlib
from scipy.stats import beta
D, OUT = sys.argv[1], sys.argv[2]
DELTA = 0.10
def cp(k, n, a=0.05):
    lo = beta.ppf(a / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - a / 2, k + 1, n - k) if k < n else 1.0
    return [round(float(lo), 4), round(float(hi), 4)]
L = lambda f: json.load(open(f"{D}/{f}.json"))
out = {"inputs": {f: hashlib.sha256(open(f"{D}/{f}.json", "rb").read()).hexdigest() for f in ("g2a", "g2b", "g3", "g4", "g5")}}
def rate(c, v, key="wrong"):
    k, n = c[v][key], c["reps"]; return {"k": k, "n": n, "rate": round(k / n, 4), "cp95": cp(k, n), "rate_over_delta": round(k / n / DELTA, 3)}
# G3
out["G3"] = [{"world": c["world"], "n": c["n"], "claim_true": c["claim_true"], "F2": rate(c, "F2"), "H1": rate(c, "H1")} for c in L("g3")["cells"]]
# G4
g4 = []
for c in L("g4")["cells"]:
    key = "correct" if c["claim_true"] else "wrong"
    g4.append({"world": c["world"], "n": c["n"], "P": len(c["policies"]), "claim_true": c["claim_true"], "measure": key,
               "F2": rate(c, "F2", key), "H1": rate(c, "H1", key)})
out["G4"] = g4
# G2
a, b = L("g2a")["cells"], L("g2b")["cells"]
assert all(not c["claim_true"] for c in a + b), "G2 cells must all be false claims"
top = sorted(a, key=lambda c: -max(c[v]["wrong"] for v in ("F2", "H1")) / c["reps"])[:5]
assert {(c["world"], c["n"]) for c in top} == {(c["world"], c["n"]) for c in b}, "stage-2 cells are not the stage-1 top 5"
out["G2_stage1"] = {"cells": len(a), "max_F2": max(c["F2"]["wrong"] / c["reps"] for c in a),
                    "max_H1": max(c["H1"]["wrong"] / c["reps"] for c in a),
                    "cells_over_delta_F2": sum(c["F2"]["wrong"] / c["reps"] > DELTA for c in a),
                    "cells_over_delta_H1": sum(c["H1"]["wrong"] / c["reps"] > DELTA for c in a)}
out["G2_stage2"] = [{"world": c["world"], "n": c["n"], "F2": rate(c, "F2"), "H1": rate(c, "H1"),
                     "stage1_F2": round([x for x in a if (x["world"], x["n"]) == (c["world"], c["n"])][0]["F2"]["wrong"] / 2000, 4)} for c in b]
out["G2_worst"] = {v: max((r[v] for r in out["G2_stage2"]), key=lambda z: z["rate"]) for v in ("F2", "H1")}
# G5
g5 = L("g5")["cells"]; res = {}
for key in ("a_F2", "b_mode", "c_select", "d_peek"):
    wr = [c[key]["wrong"] / c["reps"] for c in g5]
    i = max(range(len(g5)), key=lambda j: wr[j])
    tot_w = sum(c[key]["wrong"] for c in g5 if not c["claim_true"]); tot_n = sum(c["reps"] for c in g5 if not c["claim_true"])
    res[key] = {"max": round(wr[i], 4), "max_cell": [g5[i]["world"], g5[i]["n"]], "max_cp95": cp(g5[i][key]["wrong"], g5[i]["reps"]),
                "cells_over_delta": sum(w > DELTA for w in wr),
                "pooled_false_worlds": {"k": tot_w, "n": tot_n, "rate": round(tot_w / tot_n, 4)},
                "pooled_all": round(sum(c[key]["wrong"] for c in g5) / sum(c["reps"] for c in g5), 4)}
    res[key]["by_world_max"] = {}
    for c in g5:
        w = c["world"]; r = c[key]["wrong"] / c["reps"]
        res[key]["by_world_max"][w] = max(res[key]["by_world_max"].get(w, 0), round(r, 4))
out["G5"] = res
out["G5_check_a_equals_F2"] = all(c["a_F2"]["wrong"] == c["F2"]["wrong"] and c["a_F2"]["go"] == c["F2"]["go"] for c in g5)
json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
