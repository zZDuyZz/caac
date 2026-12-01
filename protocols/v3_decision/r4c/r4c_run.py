"""Amendment v3-13 candidates (design: DECISION_r4c_before_run.md). Bootstrap worlds as in G6.
Usage: python r4c_run.py REPO_ROOT POOLS_DIR MAP_JSONL OUT_JSONL STAGE CANDS [WORKERS]
STAGE dev (positions 301-500, tag r4d) | confirm (501-800, tag r4c); CANDS e.g. V0,J,JS05,JS10. Resumable."""
import dataclasses, hashlib, json, math, os, random, sys, time
from collections import defaultdict
from multiprocessing import Pool
import numpy as np

ROOT, POOLS, MAP, OUT, STAGE, CANDS = sys.argv[1:7]
WORKERS = int(sys.argv[7]) if len(sys.argv) > 7 else 2
CANDS = CANDS.split(",")
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
import m4_run as M                                   # noqa: E402
from caac.pool_v1.replay import replay              # noqa: E402
from caac.pool_v1.gap import gap_relative           # noqa: E402
from caac.pool_v1.audit import policy_lo            # noqa: E402
EPS, S, CAP, R, SIZES = 0.02, 0.20, 20_000, 5, (250, 500)
POS = {"dev": (300, 500, "r4d"), "confirm": (500, 800, "r4c")}[STAGE]
SHIFT = {"V0": None, "J": 0.0, "JS05": 0.5, "JS10": 1.0}


def init():
    M._init(POOLS, f"{ROOT}/protocols/audit_lock_v3.json")


def seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:16], 16)


def truth(sub, meta, cfg):
    inp = replay(sub, meta, cfg).audit_input
    n = len(inp.qids); B, eb = inp.big_cost, inp.big_error; sB = sum(B); out = {}
    for p in inp.policies:
        D = np.array([int(p.error[i]) - int(eb[i]) for i in range(n)], float)
        d = np.array([(1 - S) * B[i] - p.cost[i] for i in range(n)], float)
        sav = 1 - sum(p.cost) / sB if sB else None
        out[p.name] = {"delta": D.mean(), "sdD": D.std(), "dmean": d.mean(), "sdd": d.std(), "saving": sav,
                       "ok": bool(D.mean() <= EPS + 1e-12 and sav is not None and sav >= S - 1e-12)}
    return out


def margin(tr, n):
    def z(m, s):
        return math.inf if s == 0 and m > 0 else (-math.inf if s == 0 and m < 0 else (0.0 if s == 0 else m / (s / math.sqrt(n))))
    return max(min(z(EPS - t["delta"], t["sdD"]), z(t["dmean"], t["sdd"])) for t in tr.values())


def r4(inp, cfg, v):
    n, m = len(inp.qids), len(inp.policies)
    best = None
    for p in inp.policies:
        D = np.array([int(bool(p.error[i])) - int(bool(inp.big_error[i])) for i in range(n)], float)
        d = np.array([(1 - cfg.s) * inp.big_cost[i] - p.cost[i] for i in range(n)], float)
        if D.sum() / n >= cfg.eps or d.sum() <= 0:
            continue
        target = 0.8
        if SHIFT[v] is not None:
            target = math.sqrt(0.8); k = SHIFT[v]
            D = D + k * D.std() / math.sqrt(n); d = d - k * d.std() / math.sqrt(n)
            if D.mean() >= cfg.eps or d.mean() <= 0:
                continue
        g = gap_relative(list(D) if SHIFT[v] is not None else [int(x) for x in D], n, list(d), policy_lo(inp, p, cfg.s),
                         cfg.eps, cfg.delta / m, target, mode=cfg.rel_mode, hi_d=(1.0 - cfg.s) * inp.big_max)
        if g["reachable"] and (best is None or g["questions_needed"] < best["questions_needed"]):
            best = dict(g, policy=p.name)
    return None if best is None else best["questions_needed"]


def resample(byq, F, k, rng, start=0):
    rows = []
    for j in range(start, start + k):
        q = rng.choice(F)
        for r in byq[q]:
            rows.append(dataclasses.replace(r, qid=f"{q}#{j}"))
    return rows


def run_config(x):
    sub, meta, cfg, F = M._build(x)
    cid = M.config_id(x); F = sorted(F)
    byq = defaultdict(list)
    for r in sub:
        byq[r.qid].append(r)
    tr = truth(sub, meta, cfg); claim = any(t["ok"] for t in tr.values())
    runs = []
    for n0 in SIZES:
        for rep in range(R):
            rng = random.Random(seed(POS[2], cid, n0, rep))
            pilot = resample(byq, F, n0, rng)
            rep_p, sha = M._report(pilot, meta, cfg, x["pool"])
            b = M._brief(rep_p, sha)
            o = {"n0": n0, "rep": rep, "verdict": b["verdict"], "type": b["type"], "Q_report": b["questions_needed"]}
            if b["verdict"] == "GO":
                o["wrong"] = not tr.get(b["chosen"], {}).get("ok", False)
            elif b["verdict"] == "NO-GO":
                o["wrong"] = claim
            else:
                inp = replay(pilot, meta, cfg).audit_input
                Q = {v: r4(inp, cfg, v) for v in CANDS}
                if "V0" in Q and Q["V0"] != (b["questions_needed"] if b["type"] == "reachable" else None):
                    raise RuntimeError(f"V0 mismatch {cid} {n0} {rep}: {Q['V0']} vs {b['questions_needed']}")
                need = [q for q in Q.values() if q is not None and q <= CAP]
                ext = {}
                if need:
                    rng2 = random.Random(seed(POS[2], cid, n0, rep, "ext"))
                    extra = resample(byq, F, max(0, max(need) - n0), rng2, start=n0)
                    per_q = {}
                    for q in sorted(set(need)):
                        k = max(0, q - n0)
                        rows = pilot + [r for r in extra if int(r.qid.rsplit("#", 1)[1]) < n0 + k]
                        re_, he = M._report(rows, meta, cfg, x["pool"])
                        b2 = M._brief(re_, he)
                        per_q[q] = {"verdict": b2["verdict"], "sha16": he,
                                    "wrong": (b2["verdict"] == "GO" and not tr.get(b2["chosen"], {}).get("ok", False))
                                    or (b2["verdict"] == "NO-GO" and claim)}
                    for v, q in Q.items():
                        if q is not None and q <= CAP:
                            ext[v] = dict(per_q[q], Q=q, margin_Q=margin(tr, q))
                o["Q"] = Q; o["ext"] = ext
            runs.append(o)
    return {"config": cid, "n_full": len(F), "claim_true": claim, "runs": runs}


if __name__ == "__main__":
    allx = sorted(M.select(MAP), key=lambda x: hashlib.sha256(("g6|" + M.config_id(x)).encode()).hexdigest())
    xs = allx[POS[0]:POS[1]]
    done = {json.loads(l)["config"] for l in open(OUT, encoding="utf-8")} if os.path.exists(OUT) else set()
    todo = sorted([x for x in xs if M.config_id(x) not in done], key=M.config_id)
    t0 = time.time()
    with Pool(WORKERS, initializer=init) as P, open(OUT, "a", encoding="utf-8") as f:
        for i, r in enumerate(P.imap_unordered(run_config, todo, chunksize=1), 1):
            f.write(json.dumps(r, sort_keys=True) + "\n"); f.flush()
            if i % 10 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"{len(done) + i}/{len(xs)} configurations, {el / 60:.1f} min, about {el / i * (len(todo) - i) / 60:.0f} min left", flush=True)
    print(f"done: {len(xs)} configurations")
