"""Analysis of the live run, written before the run. Usage:
  python analyze_live1.py OUTDIR QIDS_FILE RESULT.json [GOLD.json]
GOLD.json ({qid: reference}) is optional; without it the references are read from GSM8K train."""
import json
import math
import random
import statistics as st
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from caac.pool_v1.audit import _order, rel_legs  # noqa: E402
from live_policy import CAP_BIG, CUT, agree, answer_of  # noqa: E402

LAM, DELTA, SALT = 14.7 / 3.8, 0.10, "caac-audit-v1"
# tested in this order, each at level 0.10; a hypothesis is tested only if all before it gave GO
SEQUENCE = [("H1", 0.05, 0.20), ("H2", 0.02, 0.20), ("H3", 0.02, 0.32)]


def grade_text(text, gold):
    from build_pool import completion_dict
    from caac.eval.answer_match import answers_match
    raw, norm = answer_of(text)
    return completion_dict(raw, norm, gold, 0, "stop", None, [], "mathverify", answers_match)["correct"]


def quant(x, q):
    x = sorted(x)
    return x[min(len(x) - 1, max(0, math.ceil(q * len(x)) - 1))]


def main(outdir, qids_file, out, gold_file=None):
    outdir = Path(outdir)
    qids = [x.strip() for x in open(qids_file) if x.strip()]
    if gold_file:
        gold = json.load(open(gold_file))
    else:
        from caac.data.benchmarks import load_benchmark
        gold = {p["id"]: p["answer"] for p in load_benchmark("gsm8k", split="train")}
    arm = {}
    for a in ("policy", "big_only"):
        rows = [json.loads(x) for x in open(outdir / f"{a}.jsonl")]
        arm[a] = {r["qid"]: r for r in rows}
        if len(arm[a]) != len(rows) or set(arm[a]) != set(qids):
            raise SystemExit(f"{a}: need exactly one record for each of the {len(qids)} questions, "
                             f"got {len(rows)} records, {len(set(arm[a]) & set(qids))} of the questions")
    P, B = arm["policy"], arm["big_only"]
    bad = [q for q in qids if (P[q]["served"] == "small") != agree(P[q]["small"])]
    if bad:
        raise SystemExit(f"{len(bad)} recorded decisions do not follow the policy, e.g. {bad[0]}")

    ep, eb, s_tok, live_big, b_tok = [], [], [], [], []
    for q in qids:
        p, b = P[q], B[q]
        text = p["small"][0]["text"] if p["served"] == "small" else p["big"]["text"]
        ep.append(int(not grade_text(text, gold[q])))
        eb.append(int(not grade_text(b["big"]["text"], gold[q])))
        s_tok.append(sum(d["out"] for d in p["small"]))
        live_big.append(p["big"]["out"] if p["big"] else 0)
        b_tok.append(b["big"]["out"])
    n = len(qids)
    D = [x - y for x, y in zip(ep, eb)]
    cost = [s + LAM * g for s, g in zip(s_tok, live_big)]
    base = [LAM * g for g in b_tok]
    order = _order(qids, SALT)

    tests, go_on = [], True
    for name, eps, s in SEQUENCE:
        d = [(1 - s) * y - x for x, y in zip(cost, base)]
        # the live escalation is its own generation, so its cost is bounded by the cap, not by the other arm
        lo, hi = -(2 * CUT + LAM * CAP_BIG), (1 - s) * LAM * CAP_BIG
        pq, ps, nq, ns = rel_legs(D, d, eps, order, DELTA, lo, lo, hi, "fixed_n")
        go = pq <= DELTA and ps <= DELTA
        nogo = min(nq, ns) <= DELTA / 2
        v = "INCONCLUSIVE" if go == nogo else ("GO" if go else "NO-GO")
        tests.append({"name": name, "eps": eps, "s": s, "p_quality": pq, "p_saving": ps,
                      "p_quality_above": nq, "p_saving_below": ns,
                      "verdict": v if go_on else "not tested", "verdict_if_tested_alone": v})
        go_on &= v == "GO"

    rng, bs = random.Random(20261222), {"excess": [], "saving": [], "saving_raw": []}
    raw_c = [s + g for s, g in zip(s_tok, live_big)]
    for _ in range(4000):
        i = rng.choices(range(n), k=n)
        bs["excess"].append(sum(D[j] for j in i) / n)
        bs["saving"].append(1 - sum(cost[j] for j in i) / sum(base[j] for j in i))
        bs["saving_raw"].append(1 - sum(raw_c[j] for j in i) / sum(b_tok[j] for j in i))
    ci = {k: [round(quant(v, .05), 5), round(quant(v, .95), 5)] for k, v in bs.items()}

    timing = [json.loads(x) for x in open(outdir / "timing.jsonl")]
    blocks = {}
    for t in timing:
        if t["complete"]:
            blocks.setdefault(t["block"], {})[t["arm"]] = t["seconds"]
    full = {b: v for b, v in blocks.items() if len(v) == 2}
    gpu = None
    if full:
        tp, tb = sum(v["policy"] for v in full.values()), sum(v["big_only"] for v in full.values())
        gpu = {"blocks_used": sorted(full), "seconds_policy": round(tp, 1), "seconds_big_only": round(tb, 1),
               "saving": round(1 - tp / tb, 4),
               "saving_by_block": {str(b): round(1 - v["policy"] / v["big_only"], 4) for b, v in sorted(full.items())}}

    def lat(xs):
        return {"mean": round(st.mean(xs), 3), "p50": round(quant(xs, .5), 3), "p95": round(quant(xs, .95), 3)}
    load = {a: lat([r["t1"] - r["t0"] for r in arm[a].values()]) for a in arm}
    alone = None
    if (outdir / "latency.jsonl").exists():
        L = [json.loads(x) for x in open(outdir / "latency.jsonl")]
        alone = {a: lat([r["seconds"] for r in L if r["arm"] == a]) for a in arm}
    esc = [i for i, q in enumerate(qids) if P[q]["served"] == "big"]
    res = {"n": n, "errors_policy": sum(ep), "errors_big_only": sum(eb),
           "excess": round(sum(D) / n, 6), "excess_ci90": ci["excess"],
           "policy_wrong_big_right": D.count(1), "policy_right_big_wrong": D.count(-1),
           "served_by_small": round(1 - len(esc) / n, 6),
           "saving_tokens_params": round(1 - sum(cost) / sum(base), 6), "saving_ci90": ci["saving"],
           "saving_raw_tokens": round(1 - sum(raw_c) / sum(b_tok), 6), "saving_raw_ci90": ci["saving_raw"],
           "escalated": len(esc), "escalated_same_length_as_big_only": sum(live_big[i] == b_tok[i] for i in esc),
           "escalated_grade_differs_from_big_only": sum(D[i] != 0 for i in esc),
           "small_draws_cut": sum(d["finish"] == "length" for q in qids for d in P[q]["small"]),
           "big_only_at_cap": sum(B[q]["big"]["finish"] == "length" for q in qids),
           "retried_requests": sum(c["tries"] > 1 for a in arm.values() for r in a.values()
                                   for c in r["small"] + ([r["big"]] if r["big"] else [])),
           "tests": tests, "gpu_time": gpu, "latency_under_load_s": load, "latency_alone_s": alone,
           "served_counts": dict(Counter(P[q]["served"] for q in qids))}
    pf = Path(__file__).with_name("predictions_live1.json")
    if pf.exists():
        pr = json.loads(pf.read_text())["intervals"]
        res["predictions"] = {k: {"interval": v, "value": res[k], "held": v[0] <= res[k] <= v[1]} for k, v in pr.items()}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:])
