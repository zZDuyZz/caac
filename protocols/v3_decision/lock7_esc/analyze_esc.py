"""Usage: python analyze_esc.py LOCK7_OUT_DIR RESULT.json    Written before the results of Lock 7 were seen.
T1 and T2 of Lock 7 again, with the escalated tokens priced at the measured speed of the large model on the escalated questions alone
(the slower of two repetitions). The small model and large-model-alone prices are those registered in Lock 7. Grades are Lock 7's."""
import json, sys
from pathlib import Path
import common7 as c
from caac.pool_v1.audit import _order, rel_legs

L = json.load(open(Path(__file__).resolve().parents[1] / "lock7" / "lock7.json"))
EPS, DELTA, CAP = L["eps"], L["delta"], L["decoding"]["max_tokens"]


def main(out, result):
    out = Path(out); gold = {int(k): v for k, v in json.load(open(out / "gold.json")).items()}
    T = {t: [json.load(open(out / f"{t}.block{i}.json", encoding="utf-8")) for i in range(L["blocks"])] for t in ("small", "big")}
    R = {t: {r["id"]: r for b in T[t] for r in b["rows"]} for t in T}
    E = [json.load(open(out / f"esc_rep{k}.json", encoding="utf-8")) for k in range(2)]
    ids = sorted(gold); ans = lambda t, i: c.answer(R[t][i]["text"], R[t][i]["finish"])
    e = [int(ans("small", i) is None) for i in ids]
    ws, wb = [int(ans("small", i) != gold[i][0]) for i in ids], [int(ans("big", i) != gold[i][0]) for i in ids]
    D = [0 if z else a - b for a, b, z in zip(ws, wb, e)]
    small, base = [R["small"][i]["out"] for i in ids], [R["big"][i]["out"] for i in ids]
    esc = [y * z for y, z in zip(base, e)]
    rate = lambda b: (b["t1"] - b["t0"]) / sum(r["out"] for r in b["rows"])
    ps, pb = max(map(rate, T["small"])), min(map(rate, T["big"]))
    pe_all = [rate(x) for x in E]; pe = max(pe_all)
    same = sum(r["out"] == R["big"][r["id"]]["out"] for r in E[0]["rows"]) / len(E[0]["rows"])
    order, tests, on = _order([f"mmp_{i}" for i in ids], L["salt"]), {}, True
    for name, s in L["tests"]:
        d = [(1 - s) * pb * y - (ps * x + pe * g) for x, g, y in zip(small, esc, base)]
        lo, hi = -(ps + pe) * CAP, (1 - s) * pb * CAP
        pq, pv, nq, nv = rel_legs(D, d, EPS, order, DELTA, lo, lo, hi, "fixed_n")
        go, no = pq <= DELTA and pv <= DELTA, min(nq, nv) <= DELTA / 2
        v = "INCONCLUSIVE" if go == no else ("GO" if go else "NO-GO")
        tests[name] = {"s": s, "p_quality": pq, "p_saving": pv, "verdict": v if on else "not tested", "verdict_if_tested_alone": v}
        on = on and v == "GO"
    sav = 1 - (ps * sum(small) + pe * sum(esc)) / (pb * sum(base))
    res = {"escalated": sum(e), "seconds_per_token": {"small": ps, "big_alone": pb, "escalated_pass": pe_all},
           "escalated_price_over_big_alone": pe / pb, "same_token_count_as_lock7": same, "saving_gpu_time": sav, "tests": tests}
    json.dump(res, open(result, "w"), indent=1)
    print(f"{sum(e)} escalated; a large-model token costs {pe / pb:.2f} times as much on them as in Lock 7's blocks; saving {100 * sav:.1f}%; "
          + ", ".join(f"{k} {v['verdict']}" for k, v in tests.items()) + f"; same token count as Lock 7 on {100 * same:.0f}%")


if __name__ == "__main__":
    main(*sys.argv[1:3])
