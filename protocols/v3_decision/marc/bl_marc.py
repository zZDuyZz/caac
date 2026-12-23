"""MARC-S and MARC-P adapted to the CAAC relative claim (design: DECISION_marc_before_run.md, hashed before any run).
Inputs as bl_methods: D (R,P,n), d (R,P,n), mc (R,P). Returns chosen index per study (-1 = defer)."""
from __future__ import annotations
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("CAAC_REPO", "/path/to/work/gh/caac"), "protocols", "v3_decision", "baselines"))
import bl_methods as M

EPS, S, ALPHA, KAPPA, NB = M.EPS, M.S, 0.10, 0.25, 1000


def boot_counts(rng, n, B=NB):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float32)        # (B, n)


def study_stats(D, d, mc, W):
    """D, d (P, n); mc (P,). Returns point margins and bootstrap margins."""
    P, n = D.shape
    md = d.mean(axis=1)
    Bbar = (md + mc) / (1 - S)                                  # equal for all policies
    mD = D.mean(axis=1)
    mq = EPS - mD; ms = md / Bbar
    bD = (W @ D.T.astype(np.float32)) / n                       # (B, P)
    bd = (W @ d.T.astype(np.float32)) / n
    bq = EPS - bD; bs = bd / Bbar[None, :]
    return mq, ms, bq, bs


def _pick(elig, score, mc):
    if not elig.any():
        return -1
    cmin = mc[elig].min()
    aff = elig & (mc <= (1 + KAPPA) * cmin + 1e-15)
    sc = np.where(aff, score, -np.inf)
    best = sc.max()
    cand = np.flatnonzero(aff & (sc >= best - 1e-15))
    return int(cand[np.argmin(mc[cand])])


def marc_s(mq, ms, bq, bs, mc, delta=0.0, alpha=ALPHA):
    m = np.minimum(mq, ms); bm = np.minimum(bq, bs)             # (P,), (B,P)
    T = (m[None, :] - bm).max(axis=1)
    Bn = len(T)
    q = np.sort(T)[int(np.ceil((1 - alpha) * Bn)) - 1]
    lower = m - q
    return _pick(lower >= delta, lower, mc), q


def marc_p(mq, ms, bq, bs, mc, delta=0.0, alpha=ALPHA):
    Bn = bq.shape[0]
    # bq = eps - boot mean(D): risk upper bound U_R -> eps - U_R is the lower alpha-quantile of bq
    k = int(np.ceil(alpha * Bn)) - 1
    lowq = np.sort(bq, axis=0)[k]; lows = np.sort(bs, axis=0)[k]
    elig = (lowq >= delta) & (lows >= delta)
    return _pick(elig, lowq + lows, mc)


def run_studies(D, d, mc, seed):
    """D, d (R,P,n); mc (R,P). One bootstrap-count matrix per study."""
    Rr, P, n = D.shape
    out = {"marc_s0": [], "marc_p0": [], "marc_p1": []}
    apparent = []
    for r in range(Rr):
        rng = np.random.default_rng(seed + r)
        W = boot_counts(rng, n)
        mq, ms, bq, bs = study_stats(D[r], d[r], mc[r], W)
        out["marc_s0"].append(marc_s(mq, ms, bq, bs, mc[r], 0.0)[0])
        out["marc_p0"].append(marc_p(mq, ms, bq, bs, mc[r], 0.0))
        out["marc_p1"].append(marc_p(mq, ms, bq, bs, mc[r], 0.01))
        ap = (mq >= 0) & (ms >= 0)
        apparent.append(int(np.where(ap, mc[r], np.inf).argmin()) if ap.any() else -1)
    return {k: np.array(v) for k, v in out.items()}, np.array(apparent)
