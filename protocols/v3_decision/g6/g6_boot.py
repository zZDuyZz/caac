"""G6: R4 and wrong-verdict rates in bootstrap worlds built from the real pools (design: DECISION_g6_before_run.md).
Usage: python g6_boot.py REPO_ROOT POOLS_DIR MAP_JSONL OUT_JSONL [WORKERS] [N_CONFIGS]
Resumable: configurations already in OUT_JSONL are skipped."""
import dataclasses, hashlib, json, math, os, random, sys, time
from collections import defaultdict
from multiprocessing import Pool

ROOT, POOLS, MAP, OUT = sys.argv[1:5]
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
NCONF = int(sys.argv[6]) if len(sys.argv) > 6 else 300
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
import m4_run as M                                   # noqa: E402
from caac.pool_v1.replay import replay              # noqa: E402
EPS, S, CAP, R, SIZES = 0.02, 0.20, 20_000, 5, (250, 500)


def init():
    M._init(POOLS, f"{ROOT}/protocols/audit_lock_v3.json")


def seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16], 16)


def truth(sub, meta, cfg):
    inp = replay(sub, meta, cfg).audit_input
    n = len(inp.qids); B, eb = inp.big_cost, inp.big_error; sB = sum(B)
    out = {}
    for p in inp.policies:
        D = [int(p.error[i]) - int(eb[i]) for i in range(n)]
        d = [(1 - S) * B[i] - p.cost[i] for i in range(n)]
        mD = sum(D) / n; sD = math.sqrt(sum((x - mD) ** 2 for x in D) / n)
        md = sum(d) / n; sd = math.sqrt(sum((x - md) ** 2 for x in d) / n)
        sav = 1 - sum(p.cost) / sB if sB else None
        ok = mD <= EPS + 1e-12 and sav is not None and sav >= S - 1e-12
        out[p.name] = {"delta": mD, "sdD": sD, "saving": sav, "dmean": md, "sdd": sd, "ok": ok}
    return out


def margin(tr, n):
    def z(m, s):
        return math.inf if s == 0 and m > 0 else (-math.inf if s == 0 and m < 0 else (0.0 if s == 0 else m / (s / math.sqrt(n))))
    return max(min(z(EPS - t["delta"], t["sdD"]), z(t["dmean"], t["sdd"])) for t in tr.values())


def resample(byq, F, k, rng, start=0):
    rows = []
    picks = [rng.choice(F) for _ in range(k)]
    for j, q in enumerate(picks, start):
        for r in byq[q]:
            rows.append(dataclasses.replace(r, qid=f"{q}#{j}"))
    return rows


def run_config(x):
    sub, meta, cfg, F = M._build(x)
    cid = M.config_id(x)
    F = sorted(F)
    byq = defaultdict(list)
    for r in sub:
        byq[r.qid].append(r)
    tr = truth(sub, meta, cfg)
    claim = any(t["ok"] for t in tr.values())
    runs = []
    for n0 in SIZES:
        for rep in range(R):
            rng = random.Random(seed("g6", cid, n0, rep))
            pilot = resample(byq, F, n0, rng)
            rep_p, sha = M._report(pilot, meta, cfg, x["pool"])
            b = M._brief(rep_p, sha)
            o = {"n0": n0, "rep": rep, "pilot": b, "margin_n0": margin(tr, n0)}
            v = b["verdict"]
            if v == "GO":
                o["wrong"] = not tr.get(b["chosen"], {}).get("ok", False)
            elif v == "NO-GO":
                o["wrong"] = claim
            elif b["type"] == "reachable":
                Q = b["questions_needed"]
                if Q is None or Q > CAP:
                    o["ext"] = {"kind": "beyond_cap", "Q": Q}
                else:
                    rng2 = random.Random(seed("g6", cid, n0, rep, "ext"))
                    extra = resample(byq, F, max(0, Q - n0), rng2, start=n0)
                    re_, he = M._report(pilot + extra, meta, cfg, x["pool"])
                    b2 = M._brief(re_, he)
                    o["ext"] = {"kind": "run", "Q": Q, "verdict": b2["verdict"], "sha16": he,
                                "margin_Q": margin(tr, Q),
                                "wrong": (b2["verdict"] == "GO" and not tr.get(b2["chosen"], {}).get("ok", False))
                                or (b2["verdict"] == "NO-GO" and claim)}
            else:
                o["unreach_claim_true"] = claim
            runs.append(o)
    return {"config": cid, "n_full": len(F), "map_verdict": x["verdict"], "claim_true": claim,
            "truth": tr, "runs": runs}


if __name__ == "__main__":
    xs = sorted(M.select(MAP), key=lambda x: hashlib.sha256(("g6|" + M.config_id(x)).encode()).hexdigest())[:NCONF]
    done = set()
    if os.path.exists(OUT):
        done = {json.loads(l)["config"] for l in open(OUT, encoding="utf-8")}
    todo = [x for x in xs if M.config_id(x) not in done]
    todo.sort(key=M.config_id)                       # grouped by pool for the worker cache
    t0 = time.time()
    with Pool(WORKERS, initializer=init) as P, open(OUT, "a", encoding="utf-8") as f:
        for i, r in enumerate(P.imap_unordered(run_config, todo, chunksize=1), 1):
            f.write(json.dumps(r, sort_keys=True) + "\n"); f.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{len(done) + i}/{len(xs)} configurations, {el / 60:.1f} min, about {el / i * (len(todo) - i) / 60:.0f} min left", flush=True)
    print(f"done: {len(xs)} configurations")
