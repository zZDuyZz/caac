"""Analysis of live run 2, written before the run. Usage:
  python analyze_live2.py OUTDIR QIDS_FILE RESULT.json [GOLD.json]
GOLD.json ({qid: reference}) is optional; without it the references are read from GSM8K train."""
import csv
import json
import math
import random
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live1"))
from analyze_live1 import LAM, SALT, grade_text, quant  # noqa: E402
from caac.pool_v1.audit import _order, rel_legs  # noqa: E402
from live_policy import CAP_BIG, CUT  # noqa: E402

DELTA, EPS, TESTS = 0.10, 0.02, [("T1", 0.10), ("T2", 0.20)]
N_CELLS = 30


def power(path):
    rows = []
    if path.exists():
        for r in csv.reader(open(path)):
            try:
                rows.append((float(r[0]), float(re.sub("[^0-9.]", "", r[1]))))
            except (ValueError, IndexError):
                pass
    return rows


def verdict(D, small, esc, base, order, s, cs, cb, k):
    """The audit's tests with cost = seconds: small tokens at cs, big tokens at cb, the policy's costs times k."""
    d = [(1 - s) * cb * y - k * (cs * x + cb * g) for x, g, y in zip(small, esc, base)]
    lo, hi = -k * (cs * CUT + cb * CAP_BIG), (1 - s) * cb * CAP_BIG
    pq, ps, nq, ns = rel_legs(D, d, EPS, order, DELTA, lo, lo, hi, "fixed_n")
    go, nogo = pq <= DELTA and ps <= DELTA, min(nq, ns) <= DELTA / 2
    return {"p_quality": pq, "p_saving": ps, "p_quality_above": nq, "p_saving_below": ns,
            "verdict": "INCONCLUSIVE" if go == nogo else ("GO" if go else "NO-GO")}


def main(outdir, qids_file, result, gold_file=None):
    outdir = Path(outdir)
    qids = [x.strip() for x in open(qids_file) if x.strip()]
    if gold_file:
        gold = json.load(open(gold_file))
    else:
        from caac.data.benchmarks import load_benchmark
        gold = {p["id"]: p["answer"] for p in load_benchmark("gsm8k", split="train")}
    C = {(c["rep"], c["load"], c["arm"]): c for c in map(json.loads, open(outdir / "cells.jsonl"))}
    log, table = power(outdir / "power.csv"), []
    price = {}
    for (rep, load, arm), c in sorted(C.items()):
        wall, sec = c["t1"] - c["t0"], [r["seconds"] for r in c["rows"]]
        w = [p for t, p in log if c["t0"] + 1 <= t <= c["t1"]]
        so, bo = sum(r["small_out"] for r in c["rows"]), sum(r["big_out"] for r in c["rows"])
        if arm in ("small_only", "big_only"):
            price[rep, load, arm] = wall / (so + bo)
        table.append({"rep": rep, "load": load, "arm": arm, "n": c["n"], "wall_seconds": wall, "small_tokens": so,
                      "big_tokens": bo, "served_by_small": sum(r["served_small"] for r in c["rows"]) / c["n"],
                      "kilojoule": st.mean(w) * wall / 1000 if w else None, "retries": sum(r["retries"] for r in c["rows"]),
                      "latency_mean": st.mean(sec), "latency_p50": quant(sec, .5), "latency_p95": quant(sec, .95)})
    for t in table:
        b = next((x for x in table if (x["rep"], x["load"], x["arm"]) == (t["rep"], t["load"], "big_only")), None)
        if b and t["arm"] != "big_only":
            t["saving_wall_time"] = 1 - t["wall_seconds"] / b["wall_seconds"]
            t["saving_params"] = 1 - (t["small_tokens"] / LAM + t["big_tokens"]) / b["big_tokens"]
            t["saving_energy"] = 1 - t["kilojoule"] / b["kilojoule"] if t["kilojoule"] and b["kilojoule"] else None
    ratio = {f"rep{r}_load{l}": price[r, l, "big_only"] / price[r, l, "small_only"]
             for r, l, a in price if a == "big_only" and (r, l, "small_only") in price}

    reps, complete = [], len(C) == N_CELLS
    for rep in (0, 1):
        P, B = C.get((rep, 256, "one_answer")), C.get((rep, 256, "big_only"))
        if not P or not B or (rep, 256, "small_only") not in price:
            complete = False
            continue
        P, B = {r["qid"]: r for r in P["rows"]}, {r["qid"]: r for r in B["rows"]}
        use = qids if set(P) == set(qids) else [q for q in qids if q in P]         # shorter only in the dry run
        if set(P) != set(B) or len(use) != len(P):
            raise SystemExit("the two arms do not hold the same questions")
        ep = [int(not grade_text(P[q]["answer"], gold[q])) for q in use]
        eb = [int(not grade_text(B[q]["answer"], gold[q])) for q in use]
        es = [int(P[q]["small_finish"] == "length" or not grade_text(P[q]["small_answer"], gold[q])) for q in use]
        D, order = [x - y for x, y in zip(ep, eb)], _order(use, SALT)
        small, esc, base = ([P[q]["small_out"] for q in use], [P[q]["big_out"] for q in use], [B[q]["big_out"] for q in use])
        audits = {}
        for load in (256, 64, 16):
            cs, cb = price[rep, load, "small_only"], price[rep, load, "big_only"]
            o = C[rep, load, "one_answer"]
            k = (o["t1"] - o["t0"]) / sum(cs * r["small_out"] + cb * r["big_out"] for r in o["rows"])
            audits[load] = {"factor": k, "saving": 1 - k * sum(cs * x + cb * g for x, g in zip(small, esc)) / (cb * sum(base)),
                            "tests": {n: {"s": s, **verdict(D, small, esc, base, order, s, cs, cb, k)} for n, s in TESTS}}
        rng, bs = random.Random(20261223), []
        for _ in range(4000):
            bs.append(sum(rng.choices(D, k=len(D))) / len(D))
        reps.append({"rep": rep, "n": len(use), "errors_policy": sum(ep), "errors_big_only": sum(eb), "errors_small_alone": sum(es),
                     "excess": sum(D) / len(D), "excess_ci90": [quant(bs, .05), quant(bs, .95)],
                     "policy_wrong_big_right": D.count(1), "policy_right_big_wrong": D.count(-1),
                     "escalated": 1 - sum(P[q]["served_small"] for q in use) / len(use),
                     "saving_tokens_params": 1 - (sum(small) / LAM + sum(esc)) / sum(base), "audits": audits})
    registered, on = {}, True
    for name, _ in TESTS:
        v = [r["audits"][256]["tests"][name]["verdict"] for r in reps]
        both = v[0] if len(v) == 2 and v[0] == v[1] else "INCONCLUSIVE"
        registered[name] = {"by_repetition": v, "verdict": both if on else "not tested"}
        on &= both == "GO"
    pred = json.load(open(Path(__file__).resolve().parent / "predictions_live2.json"))
    held = {k: {"interval": iv, "values": [r[k] for r in reps], "held": all(iv[0] <= r[k] <= iv[1] for r in reps)}
            for k, iv in pred.items()}
    json.dump({"complete": complete, "registered": registered, "predictions": held, "token_time_ratio": ratio,
               "repetitions": reps, "cells": table}, open(result, "w"), indent=1)

    def f(x, w=6, p=1):
        return " " * (w - 1) + "-" if x is None else f"{x:{w}.{p}f}"
    print("rep load arm              n  wall s  served%  saving% in: time  params  energy   p50 s   p95 s")
    for t in table:
        a, b, c = (None if t.get(k) is None else 100 * t[k] for k in ("saving_wall_time", "saving_params", "saving_energy"))
        print(f"{t['rep'] + 1:3d} {t['load']:4d} {t['arm']:13s} {t['n']:5d} {f(t['wall_seconds'], 7)} {f(100 * t['served_by_small'], 8)}"
              f" {f(a, 17)} {f(b, 7)} {f(c, 7)} {f(t['latency_p50'], 7, 2)} {f(t['latency_p95'], 7, 2)}")
    print("time of a phi-4 token / a Phi-4-mini token:", {k: round(v, 2) for k, v in ratio.items()})
    for r in reps:
        print(f"rep {r['rep'] + 1}: one_answer errs on {r['errors_policy']}, phi-4 on {r['errors_big_only']}, the small model alone on "
              f"{r['errors_small_alone']} of {r['n']}; saving in GPU time {100 * r['audits'][256]['saving']:.1f}%")
    print("registered:", json.dumps(registered))
    if not complete:
        print(f"NOT COMPLETE: {len(C)} of {N_CELLS} cells")


if __name__ == "__main__":
    main(*sys.argv[1:5])
