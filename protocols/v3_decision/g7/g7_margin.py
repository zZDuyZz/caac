"""G7 margins (design: DECISION_g7_before_run.md, hashed before any stratified number).
Step 1 only: full-pool margins per configuration and policy, n in {250, 500}.
Usage: python g7_margin.py REPO_ROOT POOLS_DIR MAP_JSONL OUT_JSONL [WORKERS] [LIMIT]"""
import json, math, sys
from multiprocessing import Pool

ROOT, POOLS, MAP, OUT = sys.argv[1:5]
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
LIMIT = int(sys.argv[6]) if len(sys.argv) > 6 else 0
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
import m4_run as M                                   # noqa: E402
from caac.pool_v1.replay import replay              # noqa: E402
EPS, S = 0.02, 0.20


def z(mean, sd, n):
    if sd == 0:
        return math.inf if mean > 0 else (-math.inf if mean < 0 else 0.0)
    return mean / (sd / math.sqrt(n))


def msd(xs):
    m = sum(xs) / len(xs)
    return m, math.sqrt(sum((x - m) ** 2 for x in xs) / len(xs))


def init():
    M._init(POOLS, f"{ROOT}/protocols/audit_lock_v3.json")


def one(x):
    sub, meta, cfg, F = M._build(x)
    inp = replay(sub, meta, cfg).audit_input
    n = len(inp.qids)
    B, eb = inp.big_cost, inp.big_error
    pols = {}
    for p in inp.policies:
        D = [int(p.error[i]) - int(eb[i]) for i in range(n)]
        d = [(1 - S) * B[i] - p.cost[i] for i in range(n)]
        mD, sD = msd(D); md, sd_ = msd(d)
        pols[p.name] = {"dq": mD, "sdq": sD, "ds": md, "sds": sd_,
                        "saving": 1 - sum(p.cost) / sum(B) if sum(B) else None,
                        "m": {str(k): min(z(EPS - mD, sD, k), z(md, sd_, k)) for k in (250, 500)}}
    best = {k: max(v["m"][k] for v in pols.values()) for k in ("250", "500")}
    return {"config": M.config_id(x), "n_full": n, "M": best, "policies": pols}


if __name__ == "__main__":
    xs = M.select(MAP)
    if LIMIT:
        xs = xs[:LIMIT]
    with Pool(WORKERS, initializer=init) as P, open(OUT, "w") as f:
        for r in P.imap(one, xs, chunksize=4):
            f.write(json.dumps(r, sort_keys=True, default=lambda v: str(v)) + "\n")
    print("done", len(xs))
