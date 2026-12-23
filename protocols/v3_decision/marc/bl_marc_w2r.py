"""W2 plasmode for MARC on a seeded subset of the M4 configurations (design: DECISION_marc_before_run.md).
Usage: python bl_marc_w2.py POOLS MAP OUT.jsonl workers"""
import sys, os, json, time, hashlib
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "/path/to/work/marc")
import bl_marc as K
import bl_w2 as W2
M, M4 = W2.M, W2.M4
import os
NS, REPS, N_FEAS, N_INF = (250, 500), int(os.environ.get("MARC_REPS","50")), 150, 150
KEYS = ("marc_s0", "marc_p0", "marc_p1")

def run_config(x):
    D, d, C, lo, hi, names, cfg = W2.extract(x)
    P, N = D.shape
    Df = D.astype(float)
    feas = (D.sum(axis=1) / N <= M.EPS + 1e-12) & (d.mean(axis=1) >= -1e-9 * max(1.0, hi))
    cid = M4.config_id(x)
    res = {"config": cid, "n_full": N, "n_policies": P, "any_feasible": bool(feas.any()), "cells": {}}
    for n in NS:
        idx = np.stack([np.random.default_rng(W2.seed_of("MARC", cid, n, r)).integers(0, N, n) for r in range(REPS)])
        Ds = np.transpose(Df[:, idx], (1, 0, 2)); ds = np.transpose(d[:, idx], (1, 0, 2))
        mc = np.transpose(C[:, idx], (1, 0, 2)).mean(axis=-1)
        out = M.run_all(Ds, ds, mc, lo, hi)
        mo, ap = K.run_studies(Ds, ds, mc, W2.seed_of("MARCB", cid, n) % (2**31))
        cell = {}
        for m in list(M.METHODS) + list(KEYS):
            ch = out[m] if m in out else mo[m]
            go = ch >= 0; viol = go & ~feas[np.maximum(ch, 0)]
            cell[m] = [int(go.sum()), int(viol.sum()), int((go & ~viol).sum())]
        res["cells"][str(n)] = cell
    return res

def main():
    pools, mp, outp, workers = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    lock = os.path.join(M.REPO, "protocols", "audit_lock_v3.json")
    allc = M4.select(mp)
    order = np.random.default_rng(W2.seed_of("MARC-subset", 20261221)).permutation(len(allc))
    # feasibility of a configuration is known only after extract; take configurations in seeded order until both quotas are met
    t0 = time.time(); got = {True: 0, False: 0}; rows = []
    with Pool(workers, initializer=W2._init, initargs=(pools, lock)) as Pl:
        pos = 0
        while (got[True] < N_FEAS or got[False] < N_INF) and pos < len(order):
            batch = [allc[i] for i in order[pos:pos + 40]]; pos += 40
            for r in Pl.imap(run_config, batch):
                if got[r["any_feasible"]] < (N_FEAS if r["any_feasible"] else N_INF):
                    got[r["any_feasible"]] += 1; rows.append(r)
            print(pos, got, round(time.time() - t0), flush=True)
    rows.sort(key=lambda r: r["config"])
    with open(outp, "w") as f:
        for r in rows: f.write(json.dumps(r, sort_keys=True) + "\n")
    print("done", len(rows), got, round(time.time() - t0))

if __name__ == "__main__":
    main()
