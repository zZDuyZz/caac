"""Selecting on the same data: K=20 policies, none meets the claim (true excess error 0.05 > eps=0.02, saving 0.37 > s).
Wrong GO of (a) best-by-point-estimate, (b) per-policy normal interval without correction for K, (c) the audit (fixed-n F2).
Uses the W1 draw of the baseline study; no audit, lock or test code is changed. Usage: python sel_sim.py ROOT OUT.json [REPS]"""
import sys, json, hashlib
import numpy as np
ROOT, OUT = sys.argv[1:3]; REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
for p in ("src", "protocols/v3_decision/baselines", "protocols/v3_decision/relative", "protocols/v3_decision/relative_rounds/v311", "protocols/v3_decision/g2345"):
    sys.path.insert(0, f"{ROOT}/{p}")
sys.argv = ["g", ROOT, "g3", "/dev/null"]
import g2345 as G
import bl_methods as BM
import v311_methods as C
K, EXC = 20, 0.05
pol = (1.0, 0.7, 0.03, 0.03 + EXC / 0.7)
pols = [pol] * K
res = {}
for n in (128, 250, 500, 1000):
    cnt = {"point": 0, "interval": 0, "audit": 0}
    for rep in range(REPS):
        rng = np.random.default_rng(G.seed("sel", n, rep))
        D, d, mc, lo, hi, lo_pol = G.draw(pols, "uniform", n, rng, False)
        D3, d3, mc3 = D[None], d[None], mc[None]
        cnt["point"] += int(BM.naive(D3, d3, mc3, lo, hi)[1][0] >= 0)
        cnt["interval"] += int(BM.clt(D3, d3, mc3, lo, hi)[1][0] >= 0)
        cnt["audit"] += int(G.run(D3, d3, mc3, lo_pol, lo, hi)["F2"][0] >= 0)
    res[str(n)] = {k: v / REPS for k, v in cnt.items()}
    print(n, res[str(n)], flush=True)
json.dump({"K": K, "true_excess": EXC, "reps": REPS, "results": res}, open(OUT, "w"), indent=1)
