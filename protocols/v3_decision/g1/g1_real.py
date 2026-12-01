"""G1 part B: subject clustering in lurume_mmlu_pro (design: DECISION_g1_before_run.md).
Usage: python g1_real.py REPO_ROOT POOLS_DIR MAP_JSONL GROUPS_JSON OUT_PREFIX [WORKERS] [B]
Writes OUT_PREFIX_b12.json (design effect, per-subject estimates) and OUT_PREFIX_b3.jsonl (cluster bootstrap)."""
import dataclasses, hashlib, json, math, random, sys, time
from collections import defaultdict
from multiprocessing import Pool

ROOT, POOLS, MAP, GROUPS, OUT = sys.argv[1:6]
WORKERS = int(sys.argv[6]) if len(sys.argv) > 6 else 2
NB = int(sys.argv[7]) if len(sys.argv) > 7 else 200
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
import m4_run as M                                   # noqa: E402
from caac.pool_v1.replay import replay              # noqa: E402
EPS, S = 0.02, 0.20
POOL = "lurume_mmlu_pro"
G = json.load(open(GROUPS))


def init():
    M._init(POOLS, f"{ROOT}/protocols/audit_lock_v3.json")


def anova_icc(vals, groups):
    by = defaultdict(list)
    for v, g in zip(vals, groups):
        by[g].append(v)
    N = len(vals); k = len(by)
    gm = {g: sum(v) / len(v) for g, v in by.items()}
    tm = sum(vals) / N
    ssb = sum(len(v) * (gm[g] - tm) ** 2 for g, v in by.items())
    ssw = sum((x - gm[g]) ** 2 for g, v in by.items() for x in v)
    msb = ssb / (k - 1); msw = ssw / (N - k)
    m0 = (N - sum(len(v) ** 2 for v in by.values()) / N) / (k - 1)
    den = msb + (m0 - 1) * msw
    icc = (msb - msw) / den if den > 0 else 0.0
    return icc, m0, 1 + (m0 - 1) * icc


def b12(x):
    sub, meta, cfg, F = M._build(x)
    rep, sha = M._report(sub, meta, cfg, x["pool"])
    v = rep["R1_verdict"]
    inp = replay(sub, meta, cfg).audit_input
    n = len(inp.qids); grp = [G[q] for q in inp.qids]
    B, eb = inp.big_cost, inp.big_error
    pols = {}
    for p in inp.policies:
        D = [int(p.error[i]) - int(eb[i]) for i in range(n)]
        d = [(1 - S) * B[i] - p.cost[i] for i in range(n)]
        iD = anova_icc(D, grp); id_ = anova_icc(d, grp)
        pols[p.name] = {"icc_D": iD[0], "deff_D": iD[2], "icc_d": id_[0], "deff_d": id_[2], "m0": iD[1]}
    out = {"config": M.config_id(x), "map_verdict": x["verdict"], "verdict": v["verdict"], "sha16": sha,
           "chosen": v.get("chosen"), "n": n, "policies": pols}
    if v["verdict"] == "GO":
        p = next(p for p in inp.policies if p.name == v["chosen"])
        per = {}
        for g in sorted(set(grp)):
            idx = [i for i in range(n) if grp[i] == g]
            k = len(idx)
            D = [int(p.error[i]) - int(eb[i]) for i in idx]
            mD = sum(D) / k; sD = math.sqrt(sum((t - mD) ** 2 for t in D) / max(1, k - 1))
            cs = sum(p.cost[i] for i in idx); bs = sum(B[i] for i in idx)
            sav = 1 - cs / bs if bs else None
            dd = [(1 - S) * B[i] - p.cost[i] for i in idx]
            md = sum(dd) / k; sdd = math.sqrt(sum((t - md) ** 2 for t in dd) / max(1, k - 1))
            per[g] = {"n": k, "delta_hat": mD, "se_delta": sD / math.sqrt(k), "saving": sav,
                      "d_mean": md, "se_d": sdd / math.sqrt(k)}
        out["per_subject"] = per
    return out


def b3(args):
    x, b = args
    sub, meta, cfg, F = M._build(x)
    rng = random.Random(int(hashlib.sha256(f"g1b|{M.config_id(x)}|{b}".encode()).hexdigest()[:15], 16))
    subjects = sorted(set(G[q] for q in F))
    draw = [rng.choice(subjects) for _ in subjects]
    byq = defaultdict(list)
    for r in sub:
        byq[r.qid].append(r)
    rows = []
    cnt = defaultdict(int)
    for s in draw:
        cnt[s] += 1
        c = cnt[s]
        for q in F:
            if G[q] == s:
                for r in byq[q]:
                    rows.append(r if c == 1 else dataclasses.replace(r, qid=f"{q}#{c}"))
    rep, sha = M._report(rows, meta, cfg, x["pool"])
    return {"config": M.config_id(x), "b": b, "verdict": rep["R1_verdict"]["verdict"], "sha16": sha,
            "chosen": rep["R1_verdict"].get("chosen"), "n": len({r.qid for r in rows})}


if __name__ == "__main__":
    xs = [x for x in M.select(MAP) if x["pool"] == POOL]
    t0 = time.time()
    with Pool(WORKERS, initializer=init) as P:
        res = list(P.imap(b12, xs))
        json.dump(res, open(OUT + "_b12.json", "w"), indent=1, sort_keys=True, default=str)
        print("b12 done", len(res), round(time.time() - t0), "s", flush=True)
        if NB:
            jobs = [(x, b) for x in xs for b in range(NB)]
            with open(OUT + "_b3.jsonl", "w") as f:
                for i, r in enumerate(P.imap(b3, jobs, chunksize=2)):
                    f.write(json.dumps(r, sort_keys=True) + "\n")
                    if i % 200 == 0:
                        print(f"b3 {i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("done", round(time.time() - t0), "s")
