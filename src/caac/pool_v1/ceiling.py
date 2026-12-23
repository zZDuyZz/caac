"""Can ANY router meet the claim?  (relative claim, one small and one large model)

A router is any rule that returns, for each question, the recorded answer of the small model (it then pays at least
the small model's cost A) or the recorded answer of the large one (it pays at least B). It may decide before, after or
during the small model's generation, may be trained on anything, may randomise and may even know the right answers.

Let D = E_small - E_big in {-1, 0, 1}. If a router has excess error at most eps and saves at least s, then for every
multiplier k >= 0:      E[ min(B, A + k D) - (1 - s) B - k eps ] <= 0.
Proof. Per question the router's cost plus k times its excess error is at least B (large answer, excess 0) or at least
A + k D (small answer), hence at least the minimum. Its mean is at most (1 - s) E[B] + k eps.

So evidence that this mean is positive for some k rules out every router at once, with no correction for how many
policies were tried. The test bets on it; multiplier and stake use earlier rows only, so the wealth is a nonnegative
supermartingale whenever some router meets the claim, and Ville's inequality bounds the error at every level.
The largest s that survives gives a certified ceiling on the saving of any router; the tests are nested in s.

Not covered: routers that may call a third model or draw new answers. For k recorded draws of the small model, pass
D = min over the draws and A = cost of the cheapest draw."""
from __future__ import annotations

import math

MULTIPLIERS = (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)     # in units of the mean of B so far
CAP, FIRST, BLOCKS = 0.9, 20, 16


def _edges(n: int) -> list[int]:
    if n <= FIRST:
        return [n]
    r = (n / FIRST) ** (1 / (BLOCKS - 1))
    return sorted({min(n, int(FIRST * r ** i + 1e-9)) for i in range(BLOCKS)} | {FIRST, n})


def _gap(a: float, b: float, d: float, k: float, eps: float, s: float) -> float:
    return min(b, a + k * d) - (1.0 - s) * b - k * eps


def no_router_p(small_cost, big_cost, excess, *, eps: float, s: float, big_max: float) -> float:
    """p-value against H0: some router has excess error <= eps and saving >= s (small = no router does).
    Rows must be in an order that does not depend on their outcomes; big_max is the cap of B fixed before the data."""
    n = len(big_cost)
    if not (len(small_cost) == len(excess) == n):
        raise ValueError("the three columns must have the same length")
    if not (0.0 <= eps < 1.0 and s < 1.0):
        raise ValueError("need 0 <= eps < 1 and s < 1")
    if any(not (0.0 <= b <= big_max) for b in big_cost) or any(a < 0 for a in small_cost):
        raise ValueError("a cost lies outside its declared range")
    if any(d not in (-1, 0, 1) for d in excess):
        raise ValueError("excess must be -1, 0 or 1")
    edges, logk, best = _edges(n), 0.0, 0.0
    for lo_i, hi_i in zip(edges[:-1], edges[1:]):
        m = sum(big_cost[:lo_i]) / lo_i
        pick = None
        for u in MULTIPLIERS:
            k = u * m
            w = [_gap(small_cost[i], big_cost[i], excess[i], k, eps, s) for i in range(lo_i)]
            mu = sum(w) / lo_i
            if mu <= 0:
                continue
            q = sum(x * x for x in w) / lo_i
            floor = k * (1.0 + eps) + max(0.0, 1.0 - s) * big_max            # w >= -floor for every row
            stake = min(CAP / floor, 0.7 * mu / (q + 1e-300))
            growth = stake * mu - 0.5 * stake * stake * q
            if pick is None or growth > pick[0]:
                pick = (growth, k, stake)
        if pick is None:
            continue
        _, k, stake = pick
        for i in range(lo_i, hi_i):
            logk += math.log1p(stake * _gap(small_cost[i], big_cost[i], excess[i], k, eps, s))
            best = max(best, logk)
    return min(1.0, math.exp(-best))


def saving_ceiling(small_cost, big_cost, excess, *, eps: float, delta: float, big_max: float, step: float = 0.01):
    """Smallest s on the grid at which every router is ruled out and stays so for all larger grid values
    (None if none is): with probability at least 1 - delta no router with excess error <= eps saves s or more."""
    s, last = 1.0 - step, None
    while s > -1.0:
        if no_router_p(small_cost, big_cost, excess, eps=eps, s=s, big_max=big_max) > delta:
            return last
        last, s = round(s, 10), round(s - step, 10)
    return last


def perfect_router_saving(small_cost, big_cost, excess, *, eps: float) -> float:
    """Point estimate of the most a router that knows the answers could save (dual of the knapsack), no guarantee."""
    n = len(big_cost)
    m = sum(big_cost) / n
    f = lambda k: sum(min(b, a + k * d) for a, b, d in zip(small_cost, big_cost, excess)) / n - k * eps   # concave in k
    lo, hi = 0.0, 1e4 * m
    for _ in range(200):
        x, y = lo + (hi - lo) / 3, hi - (hi - lo) / 3
        if f(x) < f(y):
            lo = x
        else:
            hi = y
    return 1.0 - max(f(0.0), f((lo + hi) / 2)) / m
