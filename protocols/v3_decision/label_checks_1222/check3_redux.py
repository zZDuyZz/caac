"""Check 3, summary. Usage: python check3_redux.py DIR (DIR holds build.json and out_original, out_dropped, out_regraded)."""
import collections, json, sys
from pathlib import Path
d = Path(sys.argv[1]); H = Path(__file__).resolve().parent; k = lambda r: f"{r['small']}|{r['big']}"
M = {n: {k(r): r for r in map(json.loads, open(d / f"out_{n}/map.jsonl"))} for n in ("original", "dropped", "regraded")}
S = {"build": json.load(open(d / "build.json")), "pairs": len(M["original"])}
def small_alone(n, r): return next(q["delta_hat"] for q in json.load(open(d / f"out_{n}/reports/{r['report']}"))["R2_estimates"]["all_policies"] if q["policy"] == "k1_tau1_cutnone_escalate")
for n, m in M.items():
    S[n] = {"n": next(iter(m.values()))["n"], "verdicts": dict(collections.Counter(r["verdict"] for r in m.values()))}
    if n != "original":
        S[n]["moves"] = {f"{M['original'][p]['verdict']} -> {r['verdict']}: {p}": 1 for p, r in m.items() if r["verdict"] != M["original"][p]["verdict"]}
        S[n]["same"] = len(m) - len(S[n]["moves"]); S[n]["max_shift_excess_pts"] = max(abs(small_alone(n, r) - small_alone("original", M["original"][p])) for p, r in m.items()) * 100
    S[n]["big_error_gpt4"] = next(r["big_only_error"] for r in m.values() if r["big"] == "gpt-4-1106-preview")
(H / "check3_redux.json").write_text(json.dumps(S, indent=1) + "\n"); print(json.dumps(S, indent=1))
