"""G1-R: the G1 part A worlds audited at the cluster level (design: DECISION_g1r_before_run.md).
Usage: python g1r_w1.py REPO_ROOT REPS OUT.json [WORKERS]"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
import g1_w1 as G                                    # noqa: E402  (same draws, same paths)
from caac.pool_v1.audit import _order, DEFAULT_SALT  # noqa: E402

BATCH = G.BATCH


def to_clusters(D, d, n, m, seed):
    k = -(-n // m)
    # D, d are in the audit order of questions; recover generation order from the same qids
    qids = [f"q{seed:x}_{i}" for i in range(n)]
    order = np.array(_order(qids, DEFAULT_SALT))
    gen_idx = np.empty(n, dtype=int); gen_idx[np.arange(n)] = order          # position j holds question order[j]
    cl = gen_idx // m                                                         # cluster of each audited column
    Dm = np.zeros((D.shape[0], k)); dm = np.zeros((d.shape[0], k)); cnt = np.bincount(cl, minlength=k)
    for j in range(k):
        sel = cl == j
        Dm[:, j] = D[:, sel].mean(1); dm[:, j] = d[:, sel].mean(1)
    corder = np.array(_order([f"c{seed:x}_{j}" for j in range(k)], DEFAULT_SALT))
    return Dm[:, corder], dm[:, corder]


def cell(args):
    name, n, kap, m, r0, r1 = args
    import hashlib
    Ds, ds, mcs = [], [], []
    for rep in range(r0, r1):
        D, d, mc, lo, hi, _ = G.draw(name, n, rep, kap, m)
        seed = int(hashlib.sha256(f"g1c|{name}|{n}|{kap}|{m}|{rep}".encode()).hexdigest()[:15], 16)
        Dm, dm = to_clusters(D, d, n, m, seed)
        Ds.append(Dm); ds.append(dm); mcs.append(mc)
    out = G.C.run_cands(np.stack(Ds), np.stack(ds), np.stack(mcs), G.lo_pol_of(name), lo, hi, names=G.MODES)
    return (name, n, kap, m, r0), {v: out[v][1].tolist() for v in G.MODES}


def main():
    reps, outp = int(sys.argv[2]), sys.argv[3]
    workers = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    names = list(G.R.SCEN)
    jobs = [(nm, n, kap, m, r0, min(reps, r0 + BATCH)) for kap, m in G.GRID for nm in names for n in G.R.NS
            for r0 in range(0, reps, BATCH)]
    acc = {}; t0 = time.time()
    with Pool(workers) as P:
        for i, (key, ch) in enumerate(P.imap_unordered(cell, jobs, chunksize=1)):
            acc[key] = ch
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    cells = []
    for kap, m in G.GRID:
        for nm in names:
            cl, feas = G.W.feasible(nm)
            for n in G.R.NS:
                parts = sorted(k for k in acc if k[:4] == (nm, n, kap, m))
                row = {"scenario": nm, "n": n, "kappa": kap, "m": m, "reps": reps, "claim_true": bool(cl)}
                for v in G.MODES:
                    ch = np.array(sum((acc[k][v] for k in parts), []))
                    go = ch >= 0; viol = go & ~feas[np.maximum(ch, 0)]
                    row[v] = {"go": int(go.sum()), "false_go": int(viol.sum()), "correct_go": int((go & ~viol).sum())}
                cells.append(row)
    json.dump({"reps": reps, "grid": G.GRID, "modes": G.MODES, "cells": cells, "unit": "cluster mean",
               "seconds": round(time.time() - t0)}, open(outp, "w"), indent=1, sort_keys=True)
    print("seconds", round(time.time() - t0))


if __name__ == "__main__":
    main()
