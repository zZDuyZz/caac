"""P5c: what grading errors do to the verdict. Design: DECISION_noise_before_run.md (hashed before the run).
Usage: python grader_noise.py REPO_ROOT OUT_JSON [REPS=300] [WORKERS=2] [N=1000]
Worlds as in tests/test_pool_v1_boundary.py (single policy, big-model error 0.2, saving strong: q=0.8). The TRUE excess error
of the policy is Delta in {0.025, 0.03, 0.04} (the claim, eps=0.02, is FALSE). The audit sees noisy grades.
S  f : each model's grade of each question is flipped independently with probability f (symmetric noise).
Ls a : a wrong answer of the SMALL model is graded correct with probability a (lenient to the small model).
Lb a : the same for the BIG model (lenient to the big model).
An escalated question carries the big model's (noisy) grade, so D = 0 on it exactly, as the replay requires."""
import json, math, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = sys.argv[1]; sys.path.insert(0, f"{ROOT}/src")
from caac.pool_v1.audit import AuditInput, PolicyData, audit3      # noqa: E402

EPS, S, DELTA, ALPHA, PB, V = 0.02, 0.20, 0.10, 0.10, 0.2, 0.3
Q = 0.8
DELTAS = (0.025, 0.03, 0.04)
SETTINGS = [("S", 0.0), ("S", 0.02), ("S", 0.05), ("S", 0.10), ("S", 0.20),
            ("Ls", 0.02), ("Ls", 0.05), ("Ls", 0.10), ("Ls", 0.20), ("Lb", 0.05), ("Lb", 0.20)]


def u_for(dt, q):
    return (dt / q + PB * V) / (1 - PB)


def world(seed, n, dt, kind, a):
    rng = np.random.default_rng(seed)                      # the world (true grades, costs) is the same in every setting
    B = rng.uniform(0.5, 1.5, n); eb = rng.random(n) < PB
    conf = rng.random(n) < Q
    u = min(max(u_for(dt, Q), 0), 1); r = rng.random(n)
    es = np.where(eb, ~(r < V), (r < u))
    cost_a = rng.uniform(0, 0.4, n)
    nr = np.random.default_rng(seed + 10_000_019)          # the grader's errors
    if kind == "S":
        es = es ^ (nr.random(n) < a); eb = eb ^ (nr.random(n) < a)
    elif kind == "Ls":
        es = es & ~(nr.random(n) < a)
    elif kind == "Lb":
        eb = eb & ~(nr.random(n) < a)
    err = np.where(conf, es, eb)
    cost = cost_a + np.where(conf, 0.0, B)
    pol = PolicyData("p0", [True] * n, err.tolist(), cost.tolist(), small_part=cost_a.tolist(), small_cap=0.4)
    return AuditInput([f"q{i}" for i in range(n)], B.tolist(), [pol], c_max=4.5, small_max=0.5, big_max=4.0, big_error=eb.tolist())


def job(args):
    dt, kind, a, reps, n, base = args
    go = ng = 0
    for k in range(reps):
        r = audit3(world(base + k, n, dt, kind, a), alpha=ALPHA, delta=DELTA, s=S, claim="relative", eps=EPS, rel_mode="fixed_n")
        go += r.verdict == "GO"; ng += r.verdict == "NO-GO"
    return {"delta": dt, "kind": kind, "a": a, "reps": reps, "n": n, "GO": go, "NOGO": ng}


if __name__ == "__main__":
    OUT = sys.argv[2]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 300
    W = int(sys.argv[4]) if len(sys.argv) > 4 else 2; N = int(sys.argv[5]) if len(sys.argv) > 5 else 1000
    jobs = [(dt, k, a, REPS, N, 5_000 + 1000 * i) for i, dt in enumerate(DELTAS) for (k, a) in SETTINGS]
    t0 = time.time(); res = []
    with Pool(W) as P:
        for i, r in enumerate(P.imap(job, jobs), 1):
            res.append(r)
            if i % 3 == 0: print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    json.dump(res, open(OUT, "w"), indent=1)
    for r in res:
        print(f"Delta={r['delta']:.3f} {r['kind']:2s} a={r['a']:.2f}  wrong-GO={r['GO']/r['reps']:.3f}  NO-GO={r['NOGO']/r['reps']:.3f}")
