"""G7 analysis (design: DECISION_g7_before_run.md). Usage: python g7_analyze.py M4_RUNS G7_MARGINS M4_SUMMARY OUT_JSON
Event definitions copied from m4_analyze.py (EPS 0.02, S 0.20, clear test 0.05); stops unless the strata sum to
the M4 totals exactly."""
import json, math, random, sys
from collections import defaultdict

runs_p, mar_p, summ_p, out_p = sys.argv[1:5]
EPS, S, ALPHA_CLEAR = 0.02, 0.20, 0.05
BANDS = [(-math.inf, -3, "(-inf,-3]"), (-3, -1, "(-3,-1]"), (-1, 1, "(-1,1)"), (1, 3, "[1,3)"), (3, math.inf, "[3,inf)")]


def band(m):
    m = float(m)
    if m <= -3: return "(-inf,-3]"
    if m <= -1: return "(-3,-1]"
    if m < 1: return "(-1,1)"
    if m < 3: return "[1,3)"
    return "[3,inf)"


R = {json.loads(l)["config"]: json.loads(l) for l in open(runs_p)}
G = {json.loads(l)["config"]: json.loads(l) for l in open(mar_p)}
assert set(R) == set(G), "configuration sets differ"
assert all(R[c]["c0_ok"] for c in R)
EV = ("runs", "sub_GO", "sub_NOGO", "sub_INC", "E1", "E2", "E3_point", "E3_clear", "E4")


def events(c, n_sub, big_only=False):
    """per configuration and stratum: {band: {event: [num, den]}}"""
    out = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for x in R[c]["runs"]:
        if n_sub is not None and x["n_sub"] != n_sub:
            continue
        k = str(x["n_sub"]); s, f, v = x["sub"], x["follow"], x["sub"]["verdict"]
        bM = band(G[c]["M"][k])
        e = out[bM]
        e["runs"][1] += 1
        for name, val in (("sub_GO", "GO"), ("sub_NOGO", "NO-GO"), ("sub_INC", "INCONCLUSIVE")):
            e[name][1] += 1; e[name][0] += v == val
        if v == "INCONCLUSIVE" and s["type"] == "reachable" and f["kind"] == "extension":
            e["E1"][1] += 1; e["E1"][0] += f["verdict"] == "GO"
        if v == "INCONCLUSIVE" and s["type"] == "unreachable":
            e["E2"][1] += 1; e["E2"][0] += R[c]["full_verdict"] == "GO"
        if v == "NO-GO":
            e["E4"][1] += 1; e["E4"][0] += R[c]["full_verdict"] == "GO"
        if v == "GO":
            mc = G[c]["policies"][s["chosen"]]["m"][k]
            e3 = out[band(mc)]
            pv = (f["delta_hat"] is not None and f["delta_hat"] > EPS) or (f["saving"] is not None and f["saving"] < S)
            cv = ((f["p_risk_above"] is not None and f["p_risk_above"] <= ALPHA_CLEAR)
                  or (f["p_saving_below"] is not None and f["p_saving_below"] <= ALPHA_CLEAR))
            e3["E3_point"][1] += 1; e3["E3_point"][0] += pv
            e3["E3_clear"][1] += 1; e3["E3_clear"][0] += cv
    return out


def table(cs, n_sub, B=2000):
    per = {c: events(c, n_sub) for c in cs}
    res = {}
    for _, _, b in BANDS:
        row = {}
        for ev in EV:
            num = sum(per[c][b][ev][0] for c in cs if b in per[c]); den = sum(per[c][b][ev][1] for c in cs if b in per[c])
            row[ev] = {"num": num, "den": den, "rate": num / den if den else None}
            if den and ev not in ("runs",):
                rng = random.Random(0); cl = [c for c in cs if b in per[c] and per[c][b][ev][1]]
                vals = []
                for _ in range(B):
                    smp = [rng.choice(cl) for _ in cl]
                    dd = sum(per[c][b][ev][1] for c in smp)
                    vals.append(sum(per[c][b][ev][0] for c in smp) / dd if dd else 0)
                vals.sort(); row[ev]["ci95_cluster"] = [vals[int(.025 * B)], vals[int(.975 * B) - 1]]
        row["configs"] = sum(1 for c in cs if b in per[c] and per[c][b]["runs"][1])
        res[b] = row
    return res


cfgs = sorted(R)
out = {"n_configs": len(cfgs)}
for n_sub in (250, 500, None):
    out[str(n_sub or "all")] = table(cfgs, n_sub)
big = [c for c in cfgs if G[c]["n_full"] >= 3000]
out["sensitivity_n_full_ge_3000"] = {"n_configs": len(big), "all": table(big, None) if big else None}
# sanity: strata sum to the M4 totals
M4 = json.load(open(summ_p))
chk = {"E1": "E1_reachable_goes_GO", "E2": "E2_unreachable_full_GO", "E3_point": "E3_GO_point_violation",
       "E3_clear": "E3_GO_clear_violation", "E4": "E4_NOGO_full_GO"}
for k, m4k in chk.items():
    num = sum(out["all"][b][k]["num"] for _, _, b in BANDS); den = sum(out["all"][b][k]["den"] for _, _, b in BANDS)
    assert (num, den) == (M4["all"][m4k]["num"], M4["all"][m4k]["den"]), (k, num, den, M4["all"][m4k])
out["sanity_strata_sum_to_M4"] = True
json.dump(out, open(out_p, "w"), indent=1, sort_keys=True)
for b in [b for _, _, b in BANDS]:
    r = out["all"][b]
    f = lambda e: f"{r[e]['num']}/{r[e]['den']}"  # noqa: E731
    print(f"{b:>10} cfg {r['configs']:>5} runs {r['runs']['den']:>6} GO {r['sub_GO']['num']:>5} | E1 {f('E1'):>10} E2 {f('E2'):>10} "
          f"E3pt {f('E3_point'):>9} E3cl {f('E3_clear'):>8} E4 {f('E4'):>11}")
print("big pools (n_full>=3000):", len(big))
