"""U-b payback (design: DECISION_payback_before_run.md, hashed before any number).
Usage: python payback.py REPO_ROOT POOLS_DIR MAP_JSONL OUT_JSON [WORKERS]"""
import json, statistics, sys
from multiprocessing import Pool

ROOT, POOLS, MAP, OUT = sys.argv[1:5]
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
import m4_run as M                                   # noqa: E402
from caac.pool_v1.replay import replay              # noqa: E402


def init():
    M._init(POOLS, f"{ROOT}/protocols/audit_lock_v3.json")


def one(x):
    sub, meta, cfg, F = M._build(x)
    rep, sha = M._report(sub, meta, cfg, x["pool"])
    out = {"config": M.config_id(x), "source": x["source"], "tier": x["tier"], "pool": x["pool"],
           "small": x["small"], "big": x["big"], "measure": x["measure"], "c0_ok": sha == x["report_sha16"],
           "verdict": rep["R1_verdict"]["verdict"]}
    if not out["c0_ok"] or out["verdict"] != "GO":
        return out
    inp = replay(sub, meta, cfg).audit_input
    n = len(inp.qids)
    big = inp.big_cost
    small = [max((p.small_part[i] if p.small_part is not None else 0.0) for p in inp.policies) for i in range(n)]
    A = sum(small) + sum(big)
    cb = sum(big) / n
    S = (rep["R1_verdict"].get("certified_saving") or {}).get("value")
    out.update(n=n, audit_cost=A, mean_big=cb, S_star=S, small_over_big=(sum(small) / sum(big)) if sum(big) else None)
    if S and S > 0 and cb > 0:
        out["Q_star"] = A / (S * cb)
        out["Q_over_n"] = out["Q_star"] / n
    return out


def q(xs, p):
    xs = sorted(xs)
    k = (len(xs) - 1) * p
    lo = int(k)
    hi = min(lo + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def summ(rows):
    a = [r["Q_star"] for r in rows if "Q_star" in r]
    b = [r["Q_over_n"] for r in rows if "Q_over_n" in r]
    if not a:
        return {"n": 0}
    return {"n": len(a), "Q_star_median": statistics.median(a), "Q_star_iqr": [q(a, .25), q(a, .75)],
            "Q_over_n_median": statistics.median(b), "Q_over_n_iqr": [q(b, .25), q(b, .75)],
            "Q_over_n_min": min(b), "Q_over_n_max": max(b)}


if __name__ == "__main__":
    xs = [json.loads(l) for l in open(MAP)]
    xs = [x for x in xs if x["claim"] == "relative" and x["verdict"] == "GO"]
    xs.sort(key=lambda x: x["pool"])                 # grouped by pool for the pool cache
    with Pool(WORKERS, initializer=init) as P:
        res = P.map(one, xs, chunksize=4)
    ok = [r for r in res if r["c0_ok"] and r["verdict"] == "GO"]
    S = {"n_go_in_map": len(xs), "c0_mismatches": sum(not r["c0_ok"] for r in res), "all": summ(ok)}
    for key in ("source", "tier"):
        for v in sorted({r[key] for r in ok}):
            S[f"{key}={v}"] = summ([r for r in ok if r[key] == v])
    S["primary"] = [r for r in ok if r["tier"] == "primary"]
    json.dump({"summary": S, "rows": res}, open(OUT, "w"), indent=1, sort_keys=True)
    print(json.dumps({k: v for k, v in S.items() if k != "primary"}, indent=1))
    for r in S["primary"]:
        print("primary", r["config"], "n", r["n"], "S*", round(r["S_star"], 3), "Q*/n", round(r.get("Q_over_n", float("nan")), 2))
