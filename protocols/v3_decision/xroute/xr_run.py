"""Audit the xRouteBench pools by the official crossmap path (lock v3-13, relative claim, default mode F2).
Only change from crossmap.run: the cost-measure rule for source 'xroute' is added in memory (usd, tokens_lambda1); the lock file is untouched.
Usage: python xr_run.py REPO_ROOT POOLS_DIR LOCK OUT_DIR [WORKERS] [LIMIT_PER_POOL]"""
import hashlib, json, sys, time, copy
from multiprocessing import Pool
from pathlib import Path
ROOT, POOLS, LOCK, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
W = int(sys.argv[5]) if len(sys.argv) > 5 else 2
LIMIT = int(sys.argv[6]) if len(sys.argv) > 6 else None
sys.path.insert(0, f"{ROOT}/src")
from caac.pool_v1.config import config_from_dict
from caac.pool_v1.io import load_pool_v1
from caac.pool_v1.lock import check_config_against_lock, load_lock, lock_hash
from caac.pool_v1.replay import replay
from caac.pool_v1.report import dumps, make_report
from caac.pool_v1.crossmap import pairs_for, common_questions, policy_grid, measures_for, naive_go_relative, source_of, benchmark_of
L = copy.deepcopy(load_lock(LOCK)); L["cost"]["measures"]["xroute"] = ["usd", "tokens_lambda1"]
LH = lock_hash(LOCK); (OUT / "reports").mkdir(parents=True, exist_ok=True)

def one(job):
    pool, small, big, mname = job
    rows, _, meta, _ = load_pool_v1(POOLS / pool)
    pair = next(p for p in pairs_for(pool, rows, L) if p["small"] == small and p["big"] == big)
    q = common_questions(rows, small, big)
    sub = [r for r in rows if r.model in (small, big) and r.qid in q]
    grid = policy_grid(sub, meta, pair, L)
    ms = next(m for m in measures_for(pool, sub, meta, pair, L) if m["name"] == mname)
    a = L["audit"]
    cfg = config_from_dict({"small": small, "big": big, "alpha": a["alpha"], "delta": a["delta"], "s": a["s"], "salt": a["salt"],
                            "cost_test": a["cost_test"], "cost": ms["cost"], "policies": grid, "design": a["design"], "claim": "relative", "eps": a["eps"]})
    bad = check_config_against_lock(cfg, LOCK, caps=meta.caps)
    t0 = time.time()
    rep = make_report(sub, meta, cfg, input_info={"pool": pool, "lock": LH, "lock_status": L["status"]})
    text = dumps(rep); rid = hashlib.sha256(text.encode()).hexdigest()[:16]
    fn = f"{pool}__{small}__{big}__{mname}.json".replace("/", "_")
    (OUT / "reports" / fn).write_text(text, encoding="utf-8", newline="\n")
    v = rep["R1_verdict"]; ng = npol = None
    if v["verdict"] != "NOT RUN":
        ng, npol = naive_go_relative(replay(sub, meta, cfg), cfg.eps, cfg.s)
    cs = v.get("certified_saving") or {}
    return {"pool": pool, "benchmark": benchmark_of(pool), "small": small, "big": big, "measure": mname, "n": pair["n_common"],
            "verdict": v["verdict"], "chosen": v.get("chosen", v.get("chosen_on_half_a")), "S_star": cs.get("value"), "naive_go": ng,
            "naive_policy": npol, "big_only_error": v.get("big_only_error"), "lock_check": bad or None, "report": fn, "report_sha16": rid,
            "secs": round(time.time() - t0, 2)}

def jobs():
    out = []
    for d in sorted(p for p in POOLS.iterdir() if (p / "meta.json").exists()):
        rows, _, meta, _ = load_pool_v1(d); k = 0
        for pair in pairs_for(d.name, rows, L):
            q = common_questions(rows, pair["small"], pair["big"]); sub = [r for r in rows if r.model in (pair["small"], pair["big"]) and r.qid in q]
            for ms in measures_for(d.name, sub, meta, pair, L):
                if LIMIT and k >= LIMIT: break
                out.append((d.name, pair["small"], pair["big"], ms["name"])); k += 1
    return out

if __name__ == "__main__":
    J = jobs(); print(len(J), "configurations", flush=True); t0 = time.time(); res = []
    with Pool(W) as p:
        for i, r in enumerate(p.imap(one, J, chunksize=4)):
            res.append(r)
            if i % 100 == 0: print(i, round(time.time() - t0), "s", flush=True)
    res.sort(key=lambda x: (x["pool"], x["small"], x["big"], x["measure"]))
    with open(OUT / "map.jsonl", "w", encoding="utf-8", newline="\n") as f:
        for x in res: f.write(json.dumps(x, sort_keys=True) + "\n")
    print("done", len(res), round(time.time() - t0), "s")
