"""W1 for MARC (design: DECISION_marc_before_run.md). Usage: python bl_marc_w1.py REPS OUT.json [workers]"""
import sys, json, time, hashlib
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "/path/to/work/marc")
import bl_marc as K
import bl_w1 as W1
M, R = W1.M, W1.R
BATCH = 25
KEYS = ("marc_s0", "marc_p0", "marc_p1")

def cell(args):
    name, n, r0, r1 = args
    Ds, ds, mcs = [], [], []
    for rep in range(r0, r1):
        D, d, mc, lo, hi = W1.draw(name, n, rep)
        Ds.append(D); ds.append(d); mcs.append(mc)
    Ds, ds, mcs = np.stack(Ds), np.stack(ds), np.stack(mcs)
    out = M.run_all(Ds, ds, mcs, lo, hi)
    seed = int(hashlib.sha256(f"marc|{name}|{n}|{r0}".encode()).hexdigest()[:12], 16)
    mo, apparent = K.run_studies(Ds, ds, mcs, seed)
    res = {k: out[k].tolist() for k in M.METHODS}
    res["caac_verdict"] = out["caac_verdict"].tolist()
    for k in KEYS: res[k] = mo[k].tolist()
    res["apparent"] = apparent.tolist()
    return name, n, r0, res

def main():
    reps, outp = int(sys.argv[1]), sys.argv[2]
    workers = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    names = list(R.SCEN); names = [x for x in names if not x.startswith("X2")]
    jobs = [(nm, n, r0, min(reps, r0 + BATCH)) for nm in names for n in R.NS for r0 in range(0, reps, BATCH)]
    acc = {}; t0 = time.time(); done = 0
    with Pool(workers) as P:
        for nm, n, r0, o in P.imap_unordered(cell, jobs, chunksize=1):
            acc.setdefault((nm, n), {})[r0] = o; done += 1
            if done % 20 == 0: print(done, len(jobs), round(time.time() - t0), flush=True)
    cells = []
    for nm in names:
        cl, feas = W1.feasible(nm)
        for n in R.NS:
            parts = acc[(nm, n)]
            res = {k: sum((parts[r0][k] for r0 in sorted(parts)), []) for k in parts[0]}
            row = {"scenario": nm, "claim_true": bool(cl), "n": n, "reps": reps}
            for m in list(M.METHODS) + list(KEYS):
                ch = np.array(res[m]); go = ch >= 0
                viol = go & ~feas[np.maximum(ch, 0)]
                row[m] = {"go": int(go.sum()), "false_go": int(viol.sum()), "power": int((go & ~viol).sum())}
            ap = np.array(res["apparent"])
            for m in KEYS:
                ch = np.array(res[m]); go = ch >= 0
                row[m]["replaced"] = int((go & (ch != ap)).sum())
            cells.append(row)
    json.dump({"reps": reps, "cells": cells, "seconds": round(time.time() - t0)}, open(outp, "w"), indent=1, sort_keys=True)
    print("seconds", round(time.time() - t0))

if __name__ == "__main__":
    main()
