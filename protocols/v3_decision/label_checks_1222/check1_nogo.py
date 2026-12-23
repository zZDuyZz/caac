"""Check 1: the NO-GO quality leg under a grader that works against the policy, at eps and at the corrected eps''.
Usage: PYTHONPATH=src python protocols/v3_decision/label_checks_1222/check1_nogo.py"""
import json
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import beta, binom
from caac.pool_v1.audit import GAMMA_XC, _betting_p, p_rel_exact_above
EPS, Q, U, REPS, LEVEL = .02, .8, .3, 2000, .05
@lru_cache(None)
def exact(h, m, n, e):                                       # the exact test depends on the counts only
    tl = beta.ppf(GAMMA_XC, m, n - m + 1) if m else 0.       # same numbers as audit.p_rel_exact_above, by scipy (checked in main)
    pm = 1. if tl <= e else min(1., .5 + e / (2 * tl))
    return min(1., binom.sf(h - 1, m, pm) + GAMMA_XC)
def bet(X, lo):                                              # audit._betting_p for many samples at once (rows)
    R, n = X.shape; lmax = .5 / -lo; s1 = np.zeros(R); s2 = np.zeros(R); k = np.zeros(R); best = np.zeros(R)
    for i in range(n):
        mu = s1 / i if i else s1; var = s2 / i - mu * mu if i else s2
        lam = np.where(mu <= 0, 0., np.minimum(lmax, mu / (var + mu * mu + 1e-12)))
        k += np.log1p(lam * X[:, i]); best = np.maximum(best, k); s1 += X[:, i]; s2 += X[:, i] ** 2
    return np.minimum(1., np.exp(-best))
def rejects(D, e):
    p = bet(D - e, -1 - e); n = D.shape[1]; h = (D > 0).sum(1); m = (D != 0).sum(1)
    return np.minimum(1., 2 * np.minimum(p, [exact(int(a), int(b), n, e) for a, b in zip(h, m)])) <= LEVEL
def cell(c):
    n, rb, a, b, delta, seed = c
    v = (delta / Q + rb * U) / (1 - rb)                      # share of the large model's right answers that the served answer gets wrong
    e2 = EPS * (1 - b) + b * (1 - rb) + a * rb
    rng = np.random.default_rng(seed); s = (REPS, n)
    big = rng.random(s) < rb; served = rng.random(s) < Q; x = rng.random(s)
    pol = np.where(served, np.where(big, x >= U, x < v), big)
    bo = np.where(big & (rng.random(s) < a), False, big)                         # a wrong large answer passes
    po = np.where(served, np.where(~pol & (rng.random(s) < b), True, pol), bo)   # a right small answer fails; escalated: same grade
    D = po.astype(float) - bo.astype(float)
    for i in range(3): assert abs(bet(D[i:i + 1] - e2, -1 - e2)[0] - _betting_p((D[i] - e2).tolist(), -1 - e2, 1 - e2)) < 1e-9
    return dict(n=n, r_big=rb, a_large=a, b_small=b, true_delta=delta, eps2=round(e2, 5), reject_at_eps=float(rejects(D, EPS).mean()), reject_at_eps2=float(rejects(D, e2).mean()))
if __name__ == "__main__":
    for h, m, n, e in ((60, 90, 1000, .02), (20, 50, 1000, .02), (70, 100, 1000, .031)):
        assert abs(exact(h, m, n, e) - p_rel_exact_above([1] * h + [-1] * (m - h) + [0] * (n - m), e)) < 1e-8
    G = [(.05, 0), (.10, 0), (.20, 0), (0, .01), (0, .02), (.10, .01)]
    C = [(n, rb, a, b, d, 1000 + i) for i, (n, rb, (a, b), d) in enumerate((n, rb, g, d) for n in (1000, 3000) for rb in (.05, .20) for g in G for d in (.015, .08))]
    with Pool(2) as p: R = p.map(cell, C, chunksize=1)
    F = [r for r in R if r["true_delta"] < EPS]
    S = dict(max_wrong_at_eps=max(r["reject_at_eps"] for r in F), max_wrong_at_eps2=max(r["reject_at_eps2"] for r in F), cells=R)
    (Path(__file__).parent / "check1_nogo.json").write_text(json.dumps(S, indent=1) + "\n")
    for r in R: print(r)
    print(S["max_wrong_at_eps"], S["max_wrong_at_eps2"])
