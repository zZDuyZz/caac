"""G1 part A: W1 worlds with clustered questions (design: DECISION_g1_before_run.md).
Usage: python g1_w1.py REPO_ROOT REPS OUT.json [WORKERS] [SCENARIO_LIMIT]"""
import hashlib, json, math, sys, time
from multiprocessing import Pool
import numpy as np

ROOT = sys.argv[1]
for p in ("src", "protocols/v3_decision/baselines", "protocols/v3_decision/relative",
          "protocols/v3_decision/relative_rounds/v311"):
    sys.path.insert(0, f"{ROOT}/{p}")
import bl_w1 as W                     # noqa: E402  (registers S12-S14)
from bl_methods import R              # noqa: E402
import bl_methods as BM               # noqa: E402
import v311_methods as C              # noqa: E402
from caac.pool_v1.audit import _order, DEFAULT_SALT  # noqa: E402

MODES = ("F2", "H1")
GRID = [(0.0, 5), (0.05, 5), (0.1, 5), (0.2, 5), (0.0, 20), (0.05, 20), (0.1, 20), (0.2, 20)]
BATCH = 50


def lo_pol_of(name):
    pols, kind, _ = R.SCEN[name]
    b_max = R.cap(kind, R.MEAN_B)
    return np.array([-(c * R.cap(kind, R.MEAN_A) + BM.S * b_max) for c, *_ in pols])


def icc(X, m):
    """one-way ANOVA ICC of the rows of X (P, n) with equal groups of m (n trimmed), mean over rows"""
    P, n = X.shape
    k = n // m
    if k < 2:
        return float("nan")
    G = X[:, :k * m].reshape(P, k, m)
    gm = G.mean(-1); tm = gm.mean(-1, keepdims=True)
    msb = m * ((gm - tm) ** 2).sum(-1) / (k - 1)
    msw = ((G - gm[..., None]) ** 2).sum((-1, -2)) / (k * (m - 1))
    den = msb + (m - 1) * msw
    v = np.where(den > 0, (msb - msw) / np.where(den > 0, den, 1), np.nan)
    return float(np.nanmean(v)) if np.isfinite(v).any() else float("nan")


def draw(name, n, rep, kappa, m):
    """W1 question draws (same arithmetic as bl_w1.draw) for n + k questions, then the copy model."""
    pols, kind, _ = R.SCEN[name]
    seed = int(hashlib.sha256(f"g1c|{name}|{n}|{kappa}|{m}|{rep}".encode()).hexdigest()[:15], 16)
    rng = np.random.default_rng(seed)
    P = len(pols); k = -(-n // m); N = n + k
    A = R.draw_cost(rng, kind, R.MEAN_A, N); B = R.draw_cost(rng, kind, R.MEAN_B, N)
    big_err = rng.random(N) < R.R_B
    D = np.zeros((P, N)); Cc = np.zeros((P, N))
    for j, (c, q, a, b) in enumerate(pols):
        small = rng.random(N) < q
        u = rng.random(N)
        dk = np.where(big_err, np.where(u < a / R.R_B, -1.0, 0.0), np.where(u < b / (1 - R.R_B), 1.0, 0.0))
        D[j] = np.where(small, dk, 0.0)
        Cc[j] = c * A + np.where(small, 0.0, B)
    copy = rng.random(n) < math.sqrt(kappa)
    src = np.where(copy, n + np.arange(n) // m, np.arange(n))
    D = D[:, src]; Cc = Cc[:, src]; B = B[src]
    ic = icc(D, m)
    qids = [f"q{seed:x}_{i}" for i in range(n)]
    order = np.array(_order(qids, DEFAULT_SALT))
    D = D[:, order]; Cc = Cc[:, order]; Bo = B[order]
    a_max = max(c for c, *_ in pols) * R.cap(kind, R.MEAN_A); b_max = R.cap(kind, R.MEAN_B)
    lo, hi = -(a_max + BM.S * b_max), (1 - BM.S) * b_max
    d = (1 - BM.S) * Bo[None, :] - Cc
    return D, d, Cc.mean(axis=1), lo, hi, ic


def cell(args):
    name, n, rho, m, r0, r1 = args
    Ds, ds, mcs, ics = [], [], [], []
    for rep in range(r0, r1):
        D, d, mc, lo, hi, ic = draw(name, n, rep, rho, m)
        Ds.append(D); ds.append(d); mcs.append(mc); ics.append(ic)
    out = C.run_cands(np.stack(Ds), np.stack(ds), np.stack(mcs), lo_pol_of(name), lo, hi, names=MODES)
    return (name, n, rho, m, r0), {v: out[v][1].tolist() for v in MODES}, ics


def main():
    reps, outp = int(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    lim = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    names = list(R.SCEN)[: lim or None]
    jobs = [(nm, n, rho, m, r0, min(reps, r0 + BATCH)) for rho, m in GRID for nm in names for n in R.NS
            for r0 in range(0, reps, BATCH)]
    acc = {}; t0 = time.time()
    with Pool(workers) as Pp:
        for i, (key, ch, ics) in enumerate(Pp.imap_unordered(cell, jobs, chunksize=1)):
            acc[key] = (ch, ics)
            if i % 200 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    cells = []
    for rho, m in GRID:
        for nm in names:
            cl, feas = W.feasible(nm)
            for n in R.NS:
                parts = sorted(k for k in acc if k[:4] == (nm, n, rho, m))
                ics = sum((acc[k][1] for k in parts), [])
                row = {"scenario": nm, "n": n, "kappa": rho, "m": m, "reps": reps, "claim_true": bool(cl),
                       "icc_D": float(np.nanmean(ics))}
                for v in MODES:
                    ch = np.array(sum((acc[k][0][v] for k in parts), []))
                    go = ch >= 0
                    viol = go & ~feas[np.maximum(ch, 0)]
                    row[v] = {"go": int(go.sum()), "false_go": int(viol.sum()), "correct_go": int((go & ~viol).sum())}
                cells.append(row)
    json.dump({"reps": reps, "grid": GRID, "modes": MODES, "cells": cells, "seconds": round(time.time() - t0)},
              open(outp, "w"), indent=1, sort_keys=True)
    print("seconds", round(time.time() - t0))


if __name__ == "__main__":
    main()
