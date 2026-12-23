"""Usage: python analyze_live3.py OUTDIR RESULT.json [GOLD.json]    Written before the run."""
import json
import sys
from pathlib import Path

H = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(H / "live1"), str(H / "live2")]
from analyze_live1 import LAM, SALT, grade_text  # noqa: E402
from caac.pool_v1.audit import _order, rel_legs  # noqa: E402
from live_policy import CAP_BIG, CUT  # noqa: E402

EPS, DELTA, TESTS, REPS = 0.02, 0.10, [("T1", 0.10), ("T2", 0.20)], 3


def main(out, result, gold_file=None):
    if gold_file:
        gold = json.load(open(gold_file))
    else:
        from caac.data.benchmarks import load_benchmark
        gold = {p["id"]: p["answer"] for p in load_benchmark("gsm8k", split="train")}
    C = {(c["rep"], c["arm"]): c for c in map(json.loads, open(Path(out) / "cells.jsonl"))}
    reps = []
    for rep in range(REPS):
        p, b = C[rep, "staged"], C[rep, "big_only"]
        P, B = {r["qid"]: r for r in p["rows"]}, {r["qid"]: r for r in b["rows"]}
        q = sorted(P)
        if set(P) != set(B):
            raise SystemExit("the two arms do not hold the same questions")
        w1, w2, wb = p["t"][1] - p["t"][0], p["t"][2] - p["t"][1], b["t"][1] - b["t"][0]
        small, esc, base = [P[i]["small_out"] for i in q], [P[i]["big_out"] for i in q], [B[i]["big_out"] for i in q]
        cs, ce, cb = w1 / sum(small), w2 / sum(esc), wb / sum(base)              # seconds per token; the sums are the wall times
        ep, eb = [int(not grade_text(P[i]["answer"], gold[i])) for i in q], [int(not grade_text(B[i]["answer"], gold[i])) for i in q]
        D, order, tests = [x - y for x, y in zip(ep, eb)], _order(q, SALT), {}
        for name, s in TESTS:
            d = [(1 - s) * cb * y - cs * x - ce * g for x, g, y in zip(small, esc, base)]
            lo, hi = -(cs * CUT + ce * CAP_BIG), (1 - s) * cb * CAP_BIG
            pq, ps, nq, ns = rel_legs(D, d, EPS, order, DELTA, lo, lo, hi, "fixed_n")
            go, no = pq <= DELTA and ps <= DELTA, min(nq, ns) <= DELTA / 2
            tests[name] = {"p_quality": pq, "p_saving": ps, "verdict": "INCONCLUSIVE" if go == no else ("GO" if go else "NO-GO")}
        reps.append({"rep": rep, "n": len(q), "seconds": {"small_pass": w1, "big_pass": w2, "big_only": wb}, "saving_gpu_time": 1 - (w1 + w2) / wb,
                     "saving_params": 1 - (sum(small) / LAM + sum(esc)) / sum(base), "escalated": 1 - sum(P[i]["served_small"] for i in q) / len(q),
                     "errors_policy": sum(ep), "errors_big_only": sum(eb), "excess": sum(D) / len(D), "tests": tests})
    json.dump(reps, open(result, "w"), indent=1)
    for r in reps:
        print(f"rep {r['rep'] + 1}: small {r['seconds']['small_pass']:.1f} s + phi-4 {r['seconds']['big_pass']:.1f} s against {r['seconds']['big_only']:.1f} s: "
              f"saving {100 * r['saving_gpu_time']:.1f}% of GPU time; errors {r['errors_policy']} against {r['errors_big_only']}; "
              + ", ".join(f"{k} {v['verdict']} (p {v['p_quality']:.3f}, {v['p_saving']:.2g})" for k, v in r["tests"].items()))


if __name__ == "__main__":
    main(*sys.argv[1:4])
