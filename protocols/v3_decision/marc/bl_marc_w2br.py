"""Adds the paper's two audit variants (v3-11 H1 anytime, F2 fixed-n) on the SAME draws as bl_marc_w2.py."""
import sys, os, json, time
from multiprocessing import Pool
import numpy as np
RR = "/path/to/work/gh/caac/protocols/v3_decision/relative_rounds"
for p in ("v311", "v39", "bl"):
    sys.path.insert(0, os.path.join(RR, p))
sys.path.insert(0, "/path/to/work/gh/caac/protocols/v3_decision/baselines")
import v311_methods as C
import v39_w2 as X
import bl_w2 as W2
M4 = W2.M4

def run_config(x):
    D, d, Cc, lo, hi, lo_pol, names, cfg = X.extract(x)
    P, N = D.shape; Df = D.astype(float)
    feas = (D.sum(axis=1) / N <= 0.02 + 1e-12) & (d.mean(axis=1) >= -1e-9 * max(1.0, hi))
    cid = M4.config_id(x); res = {"config": cid, "cells": {}}
    for n in (250, 500):
        idx = np.stack([np.random.default_rng(W2.seed_of("MARC", cid, n, r)).integers(0, N, n) for r in range(int(os.environ.get("MARC_REPS","50")))])
        Ds = np.transpose(Df[:, idx], (1, 0, 2)); ds = np.transpose(d[:, idx], (1, 0, 2))
        mc = np.transpose(Cc[:, idx], (1, 0, 2)).mean(axis=-1)
        out = C.run_cands(Ds, ds, mc, lo_pol, lo, hi, names=("H1", "F2"))
        cell = {}
        for v, (verd, ch) in out.items():
            go = ch >= 0; viol = go & ~feas[np.maximum(ch, 0)]
            cell[v] = [int(go.sum()), int(viol.sum()), int((go & ~viol).sum())]
        res["cells"][str(n)] = cell
    return res

def main():
    pools, mp, inp, outp = sys.argv[1:5]
    keep = {json.loads(l)["config"] for l in open(inp)}
    cfgs = [c for c in M4.select(mp) if M4.config_id(c) in keep]
    lock = os.path.join(W2.M.REPO, "protocols", "audit_lock_v3.json")
    t0 = time.time()
    with Pool(2, initializer=W2._init, initargs=(pools, lock)) as P:
        rows = list(P.imap(run_config, cfgs, chunksize=2))
    with open(outp, "w") as f:
        for r in sorted(rows, key=lambda r: r["config"]): f.write(json.dumps(r, sort_keys=True) + "\n")
    print("done", len(rows), round(time.time() - t0))

if __name__ == "__main__":
    main()
