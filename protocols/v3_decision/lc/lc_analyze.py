"""L1 learning-curve analysis (written before the run; design DECISION_lc_before_run.md).
Usage: python lc_analyze.py LC_RUNS_JSONL M4_RUNS_JSONL OUT_JSON
Stops on any C0 mismatch. Sizes 250/500 come from the M4 v3-11 runs, 'full' from the map verdict."""
import json, random, sys

lc_p, m4_p, out_p = sys.argv[1:4]
LC = {json.loads(l)["config"]: json.loads(l) for l in open(lc_p, encoding="utf-8")}
M4 = {json.loads(l)["config"]: json.loads(l) for l in open(m4_p, encoding="utf-8")}
assert set(LC) == set(M4), "configuration sets differ"
bad = [c for c in LC if not LC[c]["c0_ok"]] + [c for c in M4 if not M4[c]["c0_ok"]]
if bad:
    sys.exit(f"C0 mismatches: {len(bad)}; analysis stopped")
cfgs = sorted(LC)
SIZES = ("100", "250", "500", "1000", "2000", "full")


def per_config(c):
    """verdict counts per size for one configuration: {size: [n_GO, n_NOGO, n_INC]}"""
    out = {k: [0, 0, 0] for k in SIZES}
    runs = [(str(r["n"]), r["sub"]["verdict"]) for r in LC[c]["runs"]]
    runs += [(str(r["n_sub"]), r["sub"]["verdict"]) for r in M4[c]["runs"]]
    runs += [("full", LC[c]["full_verdict"])]
    for k, v in runs:
        out[k][{"GO": 0, "NO-GO": 1}.get(v, 2)] += 1
    return out


T = {c: per_config(c) for c in cfgs}
full = {c: LC[c]["full_verdict"] for c in cfgs}


def stats(cs):
    res = {}
    for k in SIZES:
        tot = [0, 0, 0]
        for c in cs:
            tot = [a + b for a, b in zip(tot, T[c][k])]
        n = sum(tot)
        res[k] = {"runs": n, "configs": sum(1 for c in cs if sum(T[c][k])),
                  "GO": tot[0] / n if n else None, "NO-GO": tot[1] / n if n else None, "INC": tot[2] / n if n else None}
    return res


def boot(cs, k, idx, B=2000, seed=0):
    rng = random.Random(seed)
    cs = [c for c in cs if sum(T[c][k])]
    if not cs:
        return None
    vals = []
    for _ in range(B):
        s = [rng.choice(cs) for _ in cs]
        num = sum(T[c][k][idx] for c in s)
        den = sum(sum(T[c][k]) for c in s)
        vals.append(num / den)
    vals.sort()
    return [vals[int(.025 * B)], vals[int(.975 * B) - 1]]


out = {"all": stats(cfgs), "by_full": {}, "ci95_cluster": {}, "n_configs": len(cfgs),
       "skipped_sizes": {str(n): sum(n in LC[c]["skipped_sizes"] for c in cfgs) for n in (100, 1000, 2000)}}
for fv in ("GO", "NO-GO", "INCONCLUSIVE"):
    cs = [c for c in cfgs if full[c] == fv]
    out["by_full"][fv] = stats(cs)
    out["by_full"][fv]["n_configs"] = len(cs)
for k in SIZES[:-1]:
    out["ci95_cluster"][k] = {
        "P(GO|full GO)": boot([c for c in cfgs if full[c] == "GO"], k, 0),
        "P(NO-GO|full NO-GO)": boot([c for c in cfgs if full[c] == "NO-GO"], k, 1),
        "P(GO|full NO-GO)": boot([c for c in cfgs if full[c] == "NO-GO"], k, 0),
        "P(NO-GO|full GO)": boot([c for c in cfgs if full[c] == "GO"], k, 1)}
json.dump(out, open(out_p, "w"), indent=1, sort_keys=True)
for k in SIZES:
    g, ng = out["by_full"]["GO"][k], out["by_full"]["NO-GO"][k]
    print(f"n={k:>5}: P(GO|full GO)={g['GO']:.3f}  P(NO-GO|full NO-GO)={ng['NO-GO']:.3f}  "
          f"P(GO|full NO-GO)={ng['GO']:.4f}  P(NO-GO|full GO)={g['NO-GO']:.4f}  all: GO {out['all'][k]['GO']:.3f} "
          f"NO-GO {out['all'][k]['NO-GO']:.3f} INC {out['all'][k]['INC']:.3f}")
print("C0 mismatches: 0")
