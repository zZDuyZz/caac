"""Boundary-size check of the audit3 verdict guarantees (found by the P2 audit, deviation 3-16).

World: a single policy (or |Pi| identical policies) whose relative quality gap and saving sit exactly on, or
0.005 beyond, the claim (eps = 0.02, s = 0.20). Wrong verdicts must occur with frequency <= delta (+ 3 SE).
The quick test runs by default; the full check needs CAAC_SLOW=1 (several minutes)."""
import math
import os

import numpy as np
import pytest

from caac.pool_v1.audit import AuditInput, PolicyData, audit3

EPS, S, DELTA, ALPHA = 0.02, 0.20, 0.10, 0.10
PB, V = 0.2, 0.3        # big-model error rate; P(D=-1 | big wrong, confident)


def _u(dt, q):
    return (dt / q + PB * V) / (1 - PB)


def _pool(rng, n, pols):
    B = rng.uniform(0.5, 1.5, n)
    eb = rng.random(n) < PB
    P = []
    for j, (q, dt) in enumerate(pols):
        conf = rng.random(n) < q
        u = min(max(_u(dt, q), 0), 1)
        r = rng.random(n)
        es = np.where(eb, ~(r < V), (r < u))
        err = np.where(conf, es, eb)
        a = rng.uniform(0, 0.4, n)
        cost = a + np.where(conf, 0.0, B)
        P.append(PolicyData(f"p{j}", [True] * n, err.tolist(), cost.tolist(), small_part=a.tolist(), small_cap=0.4))
    return AuditInput([f"q{i}" for i in range(n)], B.tolist(), P, c_max=4.5, small_max=0.5, big_max=4.0,
                      big_error=eb.tolist())


# name: ((q, Delta), claim_true)
SC = {
    "A both legs at boundary": ((0.4, 0.02), True),
    "B quality at boundary, saving strong": ((0.8, 0.02), True),
    "C saving at boundary, quality strong": ((0.4, 0.0), True),
    "D quality violated by .005": ((0.8, 0.025), False),
    "E saving violated by .005": ((0.395, 0.0), False),
}


def _rates(name, npol, n, reps, mode, seed):
    world = [SC[name][0]] * npol
    rng = np.random.default_rng(seed)
    go = ng = 0
    for _ in range(reps):
        r = audit3(_pool(rng, n, world), alpha=ALPHA, delta=DELTA, s=S, claim="relative", eps=EPS, rel_mode=mode)
        go += r.verdict == "GO"
        ng += r.verdict == "NO-GO"
    return go / reps, ng / reps


def _check(reps, cases):
    tol = DELTA + 3 * math.sqrt(DELTA * (1 - DELTA) / reps)
    for name, (_, true) in SC.items():
        for npol, n, mode in cases:
            go, ng = _rates(name, npol, n, reps, mode, 17 + n + npol)
            if true:
                assert ng <= tol, (name, npol, n, mode, "wrong NO-GO", ng)
            else:
                assert go <= tol, (name, npol, n, mode, "wrong GO", go)


def test_boundary_quick():
    _check(60, [(1, 300, "fixed_n")])


@pytest.mark.skipif(os.environ.get("CAAC_SLOW") != "1", reason="set CAAC_SLOW=1 (several minutes)")
def test_boundary_full():
    _check(600, [(1, 1000, "fixed_n"), (1, 1000, "anytime"), (30, 1000, "fixed_n")])
