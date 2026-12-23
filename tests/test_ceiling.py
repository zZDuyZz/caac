import random

import pytest

from caac.pool_v1.ceiling import no_router_p, perfect_router_saving, saving_ceiling


def world(rng, n, a, harm, rescue):
    A = [a * rng.uniform(0.5, 1.5) for _ in range(n)]
    B = [rng.uniform(0.5, 1.5) for _ in range(n)]
    D = [1 if (u := rng.random()) < harm else (-1 if u < harm + rescue else 0) for _ in range(n)]
    return A, B, D


def best_router(A, B, D, eps):
    """Brute force: serve every question that is not a harm and is cheaper, then harms by saving while the budget lasts."""
    n, serve = len(B), [d <= 0 and a <= b for a, b, d in zip(A, B, D)]
    budget = eps * n - sum(d for d, x in zip(D, serve) if x)
    gain = sorted((b - a for a, b, d in zip(A, B, D) if d > 0 and a < b), reverse=True)
    return (sum(b - a for a, b, x in zip(A, B, serve) if x) + sum(gain[:int(budget)])) / sum(B)


def test_dual_matches_brute_force():
    rng = random.Random(1)
    for a, h in ((0.3, 0.3), (0.6, 0.15), (0.9, 0.05)):
        A, B, D = world(rng, 4000, a, h, 0.0)
        assert abs(best_router(A, B, D, 0.02) - perfect_router_saving(A, B, D, eps=0.02)) < 2e-3


def test_error_rate_when_a_perfect_router_just_meets_the_claim():
    rng = random.Random(2)
    A, B, D = world(rng, 20000, 0.5, 0.2, 0.0)
    s = perfect_router_saving(A, B, D, eps=0.02)
    wrong = 0
    for _ in range(200):
        i = rng.choices(range(20000), k=600)
        wrong += no_router_p([A[j] for j in i], [B[j] for j in i], [D[j] for j in i], eps=0.02, s=s, big_max=1.5) <= 0.10
    assert wrong / 200 <= 0.15                      # level 0.10 plus simulation error


def test_quality_alone_can_rule_out_every_router():
    rng = random.Random(3)
    A, B, D = world(rng, 2000, 0.3, 0.6, 0.0)        # cheap model, wrong on 60 points more
    assert no_router_p(A, B, [0] * 2000, eps=0.02, s=0.4, big_max=1.5) > 0.10
    assert no_router_p(A, B, D, eps=0.02, s=0.4, big_max=1.5) < 1e-6


def test_ceiling_lies_above_the_perfect_router():
    rng = random.Random(4)
    A, B, D = world(rng, 1500, 0.5, 0.15, 0.02)
    c = saving_ceiling(A, B, D, eps=0.02, delta=0.10, big_max=1.5)
    assert perfect_router_saving(A, B, D, eps=0.02) < c < 0.75


def test_bad_input_is_refused():
    with pytest.raises(ValueError):
        no_router_p([1.0] * 30, [2.0] * 30, [0] * 30, eps=0.02, s=0.2, big_max=1.0)
    with pytest.raises(ValueError):
        no_router_p([1.0] * 30, [1.0] * 30, [2] * 30, eps=0.02, s=0.2, big_max=1.0)
