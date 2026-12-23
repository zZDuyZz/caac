"""X1: vectorised == plain loop with the same bootstrap counts. X2: simultaneous coverage of the MARC-S bound."""
import sys, numpy as np
sys.path.insert(0, "/path/to/work/marc")
import bl_marc as K
import bl_w1 as W1

def plain(D, d, mc, W, delta_s=0.0):
    P, n = D.shape; B = W.shape[0]
    md = [sum(d[k]) / n for k in range(P)]; mDk = [sum(D[k]) / n for k in range(P)]
    Bbar = (md[0] + mc[0]) / (1 - K.S)
    m = [min(K.EPS - mDk[k], md[k] / Bbar) for k in range(P)]
    T = []
    for b in range(B):
        w = W[b].astype(float)
        mb = [min(K.EPS - float(w @ D[k]) / n, float(w @ d[k]) / n / Bbar) for k in range(P)]
        T.append(max(m[k] - mb[k] for k in range(P)))
    q = sorted(T)[int(np.ceil(0.9 * B)) - 1]
    elig = [m[k] - q >= delta_s for k in range(P)]
    if not any(elig): return -1, q
    cmin = min(mc[k] for k in range(P) if elig[k])
    aff = [k for k in range(P) if elig[k] and mc[k] <= 1.25 * cmin + 1e-15]
    best = max(m[k] - q for k in aff)
    cand = [k for k in aff if m[k] - q >= best - 1e-15]
    return min(cand, key=lambda k: mc[k]), q

mism = 0
for i in range(30):
    name = ["S12_near_miss_grid", "S14_one_feasible_in_grid", "S13_heavy_saving_false"][i % 3]
    n = [150, 300, 600][i % 3]
    D, d, mc, lo, hi = W1.draw(name, n, 1000 + i)
    W = K.boot_counts(np.random.default_rng(i), n, 200)
    mq, ms, bq, bs = K.study_stats(D, d, mc, W)
    a, qa = K.marc_s(mq, ms, bq, bs, mc, 0.0)
    b, qb = plain(D.astype(float), d, mc, W)
    if a != b or abs(qa - qb) > 1e-5: mism += 1; print("MISMATCH", i, a, b, qa, qb)
print("X1 mismatches", mism, "of 30")

# X2: simultaneous coverage in a fixed world
cl, rows = W1.R.truth("S12_near_miss_grid")
import hashlib
pols = W1.R.SCEN["S12_near_miss_grid"][0][:8]
W1.R.SCEN["X2_world"] = (pols, "uniform", None)
cl, rows = W1.R.truth("X2_world")
# true joint margins: eps - delta_true ; saving margin approx (saving - s)
true_m = np.array([min(K.EPS - dl, sv - K.S) for dl, sv in rows])
cover = 0; reps = 300
for r in range(reps):
    D, d, mc, lo, hi = W1.draw("X2_world", 2400, 5000 + r)
    W = K.boot_counts(np.random.default_rng(r), 2400, 1000)
    mq, ms, bq, bs = K.study_stats(D, d, mc, W)
    _, q = K.marc_s(mq, ms, bq, bs, mc, 0.0)
    m = np.minimum(mq, ms)
    cover += bool(np.all(true_m >= m - q - 1e-12))
print("X2 simultaneous coverage", cover / reps, "(nominal 0.90)")
