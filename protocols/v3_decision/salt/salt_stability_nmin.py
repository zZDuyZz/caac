"""SALT: stability of the verdict under the question-id labelling (design: DECISION_salt_before_run.md).
Usage:  python salt_stability.py REPO_ROOT REAL_POOLS_DIR MAP_JSONL OUT_DIR [K=20] [WORKERS=2] [TIER=primary|secondary|both] [LIMIT]
        python salt_stability.py --selftest REPO_ROOT
The salt fixes the order in which the betting tests read the questions and the A/B split. Renaming the question ids
changes both in the same way, so K fresh salts = K fresh labellings of the same data. No lock, audit or validator code
is changed: the salt is an ordinary config field; salt 0 is the registered salt (it must reproduce the map).
Output: salt_stability.json (per configuration, per salt) and salt_stability_summary.json."""
import hashlib, json, math, os, sys, time
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

if sys.argv[1] == "--selftest":
    ROOT, REAL, MAP, OUT, K, WORKERS, TIER, LIMIT = sys.argv[2], None, None, None, 6, 1, "both", None
else:
    ROOT, REAL, MAP, OUT = sys.argv[1:5]
    K = int(sys.argv[5]) if len(sys.argv) > 5 else 20
    WORKERS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
    TIER = sys.argv[7] if len(sys.argv) > 7 else "primary"
    LIMIT = int(sys.argv[8]) if len(sys.argv) > 8 else None
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
from caac.pool_v1.config import config_from_dict                                  # noqa: E402
from caac.pool_v1.crossmap import common_questions, measures_for, policy_grid      # noqa: E402
from caac.pool_v1.io import load_pool_v1                                           # noqa: E402
from caac.pool_v1.lock import lock_hash, load_lock                                 # noqa: E402
from caac.pool_v1.report import dumps, make_report                                 # noqa: E402

LOCK = f"{ROOT}/protocols/audit_lock_v3.json"
L = load_lock(LOCK)
REG_SALT = L["audit"]["salt"]
SALTS = [REG_SALT] + [f"salt-stability-{i:02d}" for i in range(1, K)]   # salt 0 = registered


def brief(rep):
    v = rep["R1_verdict"]; a = v.get("action") or {}; cs = v.get("certified_saving") or {}
    return {"verdict": v["verdict"], "chosen": v.get("chosen"), "Q": a.get("questions_needed"), "S_star": cs.get("value")}


def sha16(rep):
    return hashlib.sha256(dumps(rep).encode("utf-8")).hexdigest()[:16]


def make_cfg(x_small, x_big, ms, grid, salt):
    a = L["audit"]
    return config_from_dict({"small": x_small, "big": x_big, "alpha": a["alpha"], "delta": a["delta"], "s": a["s"],
                             "salt": salt, "cost_test": a["cost_test"], "cost": ms["cost"], "policies": grid,
                             "design": a["design"], "claim": "relative", "eps": a["eps"]})


_REAL = {}


def real_pool(name):
    if name not in _REAL:
        _REAL.clear()
        rows, rerr, meta, merr = load_pool_v1(Path(REAL) / name)
        _REAL[name] = (rows, meta)
    return _REAL[name]


def run_one(x):
    rows, meta = real_pool(x["pool"])
    pair = {"small": x["small"], "big": x["big"]}
    q = common_questions(rows, pair["small"], pair["big"])
    sub = [r for r in rows if r.model in (pair["small"], pair["big"]) and r.qid in q]
    grid = policy_grid(sub, meta, pair, L)
    ms = [m for m in measures_for(x["pool"], sub, meta, pair, L) if m["name"] == x["measure"]][0]
    info = {"pool": x["pool"], "lock": lock_hash(LOCK), "lock_status": L["status"]}
    out = {"config": f"{x['pool']}|{x['small']}|{x['big']}|{x['measure']}", "tier": x["tier"], "n": len(q), "salts": []}
    for i, s in enumerate(SALTS):
        try:
            rep = make_report(sub, meta, make_cfg(pair["small"], pair["big"], ms, grid, s), input_info=info)
            b = brief(rep)
            if i == 0:
                out["salt0_matches_map"] = b["verdict"] == x["verdict"]            # verdict of the map row
                out["salt0_same_report_hash"] = sha16(rep) == x.get("report_sha16")  # may differ if the map is from another lock version
        except Exception as e:                                              # noqa: BLE001
            b = {"exception": f"{type(e).__name__}: {e}"}
        out["salts"].append(b)
    return out


def summarise(res):
    S = {"K": K, "configs": len(res), "by_tier": {}}
    for tier in sorted({r["tier"] for r in res}):
        rs = [r for r in res if r["tier"] == tier]
        const = flip = 0; kinds = Counter(); go_flip = []; sdiff = []; nogo_go = 0
        for r in rs:
            vs = [s.get("verdict") for s in r["salts"]]
            if None in vs:
                kinds["exception"] += 1; continue
            c = Counter(vs)
            if len(c) == 1:
                const += 1
            else:
                flip += 1; kinds["+".join(sorted(c))] += 1
                if "GO" in c: go_flip.append(r["config"])
                if "GO" in c and "NO-GO" in c: nogo_go += 1
            ss = [s["S_star"] for s in r["salts"] if s.get("S_star") is not None]
            if len(ss) > 1: sdiff.append(max(ss) - min(ss))
        S["by_tier"][tier] = {"configs": len(rs), "constant": const, "flip": flip, "flip_types": dict(kinds),
                              "flips_with_a_GO": len(go_flip), "GO_and_NOGO_both_seen": nogo_go,
                              "max_S_star_range": max(sdiff) if sdiff else None,
                              "median_S_star_range": sorted(sdiff)[len(sdiff) // 2] if sdiff else None,
                              "salt0_matches_map": sum(bool(r.get("salt0_matches_map")) for r in rs),
                              "salt0_same_report_hash": sum(bool(r.get("salt0_same_report_hash")) for r in rs),
                              "wrong_GO_rate_if_salt_picked_best": None}
        # a team that tries m labellings and keeps the best: fraction of configs where at least one salt says GO
        S["by_tier"][tier]["any_salt_GO"] = sum(any(s.get("verdict") == "GO" for s in r["salts"]) for r in rs)
        S["by_tier"][tier]["salt0_GO"] = sum(r["salts"][0].get("verdict") == "GO" for r in rs)
    return S


def selftest():
    from caac.pool_v1.schema import Row, Meta
    import random
    SMALL, BIG = "s", "b"
    rng = random.Random(3); rows = []
    for i in range(300):
        u = rng.random()
        for m, p, ot in ((SMALL, 0.8, 300), (BIG, 0.8, 1000)):
            rows.append(Row(qid=f"q{i}", model=m, draw=0, correct=u < p, out_tokens=ot + rng.randint(0, 50), in_tokens=100,
                            finish="stop", cost_usd=None))
    for r in rows:
        r.cost_usd = (r.out_tokens + r.in_tokens) * (1e-7 if r.model == SMALL else 5e-6)
    meta = Meta(source={"name": "t", "url": "none", "version_or_sha": "t"}, grader={"kind": "other", "name": "syn"},
                answer_equivalence="none", caps={SMALL: 8192, BIG: 32768}, prices={}, notes="", answer_keys=False,
                format="caac-pool", version="1")
    pair = {"small": SMALL, "big": BIG}
    grid = policy_grid(rows, meta, pair, L)
    ms = [m for m in measures_for("lrb_odd", rows, meta, pair, L)][0]
    info = {"pool": "syn", "lock": lock_hash(LOCK), "lock_status": L["status"]}
    res = {"config": "syn", "tier": "selftest", "n": 300, "salts": []}
    t0 = time.time()
    for s in SALTS:
        res["salts"].append(brief(make_report(rows, meta, make_cfg(SMALL, BIG, ms, grid, s), input_info=info)))
    print(json.dumps(summarise([res]), indent=1)); print("verdicts:", [b["verdict"] for b in res["salts"]], f"{(time.time()-t0)/len(SALTS):.2f}s per audit")


if __name__ == "__main__":
    if REAL is None:
        selftest(); sys.exit(0)
    import m4_run as M
    M.N_MIN = int(os.environ.get("SALT_NMIN", M.N_MIN))   # addendum: SALT_NMIN=100 also takes the configurations with fewer than 1,000 questions
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    xs = [x for x in M.select(MAP) if TIER == "both" and x["tier"] in ("primary", "secondary") or x["tier"] == TIER]
    xs.sort(key=lambda x: (x["pool"], x["small"], x["big"], x["measure"]))   # same pool consecutive: one load per pool
    if LIMIT:   # seeded random subset, not the first pools
        xs = sorted(sorted(xs, key=lambda x: hashlib.sha256(("salt|" + M.config_id(x)).encode()).hexdigest())[:LIMIT],
                    key=lambda x: (x["pool"], x["small"], x["big"], x["measure"]))
    t0 = time.time(); res = []
    with Pool(WORKERS) as P:
        for k, r in enumerate(P.imap(run_one, xs, chunksize=1), 1):
            res.append(r)
            if k % 5 == 0 or k == len(xs):
                print(f"{k}/{len(xs)} {time.time() - t0:.0f}s", flush=True)
                json.dump({"K": K, "salts": SALTS, "configs": res}, open(out / "salt_stability.json", "w"), sort_keys=True)
    json.dump({"K": K, "salts": SALTS, "configs": res}, open(out / "salt_stability.json", "w"), sort_keys=True)
    json.dump(summarise(res), open(out / "salt_stability_summary.json", "w"), indent=1, sort_keys=True)
    print(json.dumps(summarise(res), indent=1))
