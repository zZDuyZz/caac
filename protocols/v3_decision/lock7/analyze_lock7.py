"""Analysis of Lock 7, written before the run. Usage: python analyze_lock7.py OUT_DIR RESULT.json [--dry]
--dry accepts another number of questions; it is for tests of this script."""
import csv, json, math, random, re, statistics as st, sys
from collections import defaultdict
from pathlib import Path
import common7 as c
from caac.pool_v1.audit import S_GRID, _order, rel_legs
from caac.pool_v1.ceiling import perfect_router_saving, saving_ceiling

L = json.load(open(Path(__file__).resolve().parent / "lock7.json"))
EPS, DELTA, CAP = L["eps"], L["delta"], L["decoding"]["max_tokens"]


def legs(D, small, esc, base, order, s, ps, pb, eps=EPS):
    """The audit's fixed-n tests; a question costs ps per small token and pb per large token."""
    d = [(1 - s) * pb * y - (ps * x + pb * g) for x, g, y in zip(small, esc, base)]
    lo, hi = -(ps + pb) * CAP, (1 - s) * pb * CAP
    pq, pv, nq, nv = rel_legs(D, d, eps, order, DELTA, lo, lo, hi, "fixed_n")
    go, no = pq <= DELTA and pv <= DELTA, min(nq, nv) <= DELTA / 2
    return {"p_quality": pq, "p_saving": pv, "p_quality_above": nq, "p_saving_below": nv,
            "verdict": "INCONCLUSIVE" if go == no else ("GO" if go else "NO-GO")}


def sequence(*a):
    """T1, then T2 only after GO on T1."""
    out, on = {}, True
    for name, s in L["tests"]:
        r = legs(*a[:5], s, *a[5:])
        out[name] = {"s": s, **r, "verdict": r["verdict"] if on else "not tested", "verdict_if_tested_alone": r["verdict"]}
        on = on and r["verdict"] == "GO"
    return out


def certified(D, small, esc, base, order, ps, pb):
    """Largest saving of the grid certified in ascending order, with the quality test passed (None otherwise)."""
    best = None
    for s in S_GRID:
        r = legs(D, small, esc, base, order, s, ps, pb)
        if r["p_quality"] > DELTA or r["p_saving"] > DELTA:
            break
        best = s
    return best


def tolerance(D, small, esc, base, order, s, ps, pb, eb):
    """Largest share of the small model's wrong answers that the grader may pass before GO at s fails (steps of 0.5 points)."""
    n = len(eb); r = sum(eb) / n; up = r + 1.645 * math.sqrt(r * (1 - r) / n); a = None
    for k in range(0, 61):
        x = k / 200; e = EPS * (1 - x) - x * up
        if e <= 0 or legs(D, small, esc, base, order, s, ps, pb, eps=e)["verdict"] != "GO":
            break
        a = x
    return a


def quant(x, q):
    x = sorted(x); return x[min(len(x) - 1, max(0, math.ceil(q * len(x)) - 1))]


def energy(path, spans):
    rows = []
    if path.exists():
        for r in csv.reader(open(path)):
            try:
                rows.append((float(r[0]), float(re.sub("[^0-9.]", "", r[1]))))
            except (ValueError, IndexError):
                pass
    tot = 0.0
    for a, b in spans:
        w = [p for t, p in rows if a <= t <= b]
        if not w:
            return None
        tot += st.mean(w) * (b - a) / 1000
    return tot


def main(out, result, dry=False):
    out = Path(out); gold = {int(k): v for k, v in json.load(open(out / "gold.json")).items()}
    T, R = {}, {}
    for tag in ("small", "big"):
        T[tag] = [json.load(open(out / f"{tag}.block{i}.json", encoding="utf-8")) for i in range(L["blocks"])]
        rows = [r for b in T[tag] for r in b["rows"]]
        R[tag] = {r["id"]: r for r in rows}
        assert len(R[tag]) == len(rows) and set(R[tag]) == set(gold), tag
    assert all([r["id"] for r in x["rows"]] == [r["id"] for r in y["rows"]] for x, y in zip(T["small"], T["big"]))
    ids = sorted(gold); n = len(ids)
    if not dry and n < 0.98 * L["dataset"]["questions"]:
        sys.exit(f"only {n} questions")
    ans = lambda t, i: c.answer(R[t][i]["text"], R[t][i]["finish"])
    ws, wb = [int(ans("small", i) != gold[i][0]) for i in ids], [int(ans("big", i) != gold[i][0]) for i in ids]
    e = [int(ans("small", i) is None) for i in ids]
    small, base = [R["small"][i]["out"] for i in ids], [R["big"][i]["out"] for i in ids]
    esc = [y * z for y, z in zip(base, e)]
    D = [0 if z else a - b for a, b, z in zip(ws, wb, e)]
    order = _order([f"mmp_{i}" for i in ids], L["salt"])
    rate = {t: [(b["t1"] - b["t0"]) / sum(r["out"] for r in b["rows"]) for b in T[t]] for t in T}          # seconds per token
    secs = {t: sum(b["t1"] - b["t0"] for b in T[t]) for t in T}
    mean = {t: secs[t] / sum(r["out"] for r in R[t].values()) for t in T}
    PRICES = {"gpu_time": (max(rate["small"]), min(rate["big"])),               # registered: the least favourable pair of blocks
              "gpu_time_mean": (mean["small"], mean["big"]),
              "params": (L["small"]["params_per_token_b"], L["big"]["params_per_token_b"]), "raw_tokens": (1.0, 1.0)}
    save = lambda p: 1 - (p[0] * sum(small) + p[1] * sum(esc)) / (p[1] * sum(base))
    a0 = (small, esc, base, order)
    audits = {k: {"price_ratio": p[1] / p[0], "saving": save(p), "tests": sequence(D, *a0, *p), "certified_saving": certified(D, *a0, *p)}
              for k, p in PRICES.items()}
    main_p = PRICES["gpu_time"]; reg = audits["gpu_time"]["tests"]
    cutb = [int(R["big"][i]["finish"] == "length") for i in ids]
    Dw = [0 if z else a - (b and not k) for a, b, z, k in zip(ws, wb, e, cutb)]                             # every cut large reply counts as right
    keep = [j for j, i in enumerate(ids) if not cutb[j] and R["small"][i]["finish"] != "length"]
    passed = [s for name, s in L["tests"] if reg[name]["verdict"] == "GO"]
    A, B = [main_p[0] * x for x in small], [main_p[1] * y for y in base]
    o = lambda x: [x[j] for j in order]                                                                   # the ceiling reads rows in the salted order too
    Dr = [a - b for a, b in zip(ws, wb)]
    ceil = saving_ceiling(o(A), o(B), o(Dr), eps=EPS, delta=DELTA, big_max=main_p[1] * CAP)
    rng = random.Random(L["shuffle_seed"]); bs = [sum(rng.choices(D, k=n)) / n for _ in range(4000)]
    subj = defaultdict(list)
    for i, x in zip(ids, D):
        subj[gold[i][1]].append(x)
    en = {t: energy(out / "power.csv", [(b["t0"], b["t1"]) for b in T[t]]) for t in T}
    val = {"excess": sum(D) / n, "escalated": sum(e) / n, "price_ratio": audits["gpu_time"]["price_ratio"], "saving_gpu_time": audits["gpu_time"]["saving"],
           "saving_params": audits["params"]["saving"], "router_ceiling_gpu_time": ceil}
    res = {"n": n, "registered": {k: v["verdict"] for k, v in reg.items()}, "certified_saving_gpu_time": audits["gpu_time"]["certified_saving"],
           "grading_tolerance": tolerance(D, *a0, max(passed), *main_p, wb) if passed else None,
           "worst_case_cut_replies": {"excess": sum(Dw) / n, "tests": sequence(Dw, *a0, *main_p)},
           "errors_policy": sum(b if z else a for a, b, z in zip(ws, wb, e)), "errors_big_only": sum(wb), "errors_small_alone": sum(ws),
           "excess": sum(D) / n, "excess_ci90": [quant(bs, .05), quant(bs, .95)], "policy_wrong_big_right": D.count(1), "policy_right_big_wrong": D.count(-1),
           "excess_without_cut_questions": sum(D[j] for j in keep) / len(keep), "cut": {"small": sum(R["small"][i]["finish"] == "length" for i in ids), "big": sum(cutb)},
           "escalated": sum(e), "tokens": {"small": sum(small), "big_policy": sum(esc), "big_only": sum(base)}, "gpu_seconds": secs,
           "seconds_per_token_by_block": rate, "kilojoule": en,
           "saving_energy": 1 - (en["small"] + en["big"] * sum(esc) / sum(base)) / en["big"] if en["small"] and en["big"] else None,
           "router_ceiling": ceil, "perfect_router_saving": perfect_router_saving(A, B, Dr, eps=EPS), "audits": audits,
           "predictions": {k: {"interval": iv, "value": val[k], "held": val[k] is not None and iv[0] <= val[k] <= iv[1]} for k, iv in L["predictions"].items()},
           "predicted_verdicts": {k: {"predicted": v, "held": reg[k]["verdict"] == v} for k, v in L["predicted_verdicts"].items()},
           "by_subject": {k: {"n": len(v), "excess": sum(v) / len(v)} for k, v in sorted(subj.items())}}
    json.dump(res, open(result, "w"), indent=1)
    print(f"{n} questions. Errors: policy {res['errors_policy']}, large model {res['errors_big_only']}, small model alone {res['errors_small_alone']}. "
          f"Excess {100 * res['excess']:.2f} points. Escalated {100 * val['escalated']:.1f}%. Cut: small {res['cut']['small']}, large {res['cut']['big']}.")
    for k, a in audits.items():
        print(f"{k:14s} ratio {a['price_ratio']:5.2f}  saving {100 * a['saving']:6.1f}%  certified {a['certified_saving']}  "
              + "  ".join(f"{t} {v['verdict']} (alone {v['verdict_if_tested_alone']})" for t, v in a["tests"].items()))
    print("worst case for cut replies:", {k: v["verdict"] for k, v in res["worst_case_cut_replies"]["tests"].items()}, f"excess {100 * sum(Dw) / n:.2f}")
    print("no router can save more than", ceil, "| a router that knows the answers:", round(res["perfect_router_saving"], 3), "| grading tolerance", res["grading_tolerance"])
    print("predictions:", {k: (round(v["value"], 4) if v["value"] is not None else None, v["held"]) for k, v in res["predictions"].items()})
    print("REGISTERED:", res["registered"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], "--dry" in sys.argv)
