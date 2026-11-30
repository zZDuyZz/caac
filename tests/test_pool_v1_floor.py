"""R4 minimum for the relative claim: the floor of the quality test of the declared mode (report wording only).

Before this change the relative R4 printed the floor of the exact harm-count test (114 / 283 at eps = 0.02,
|Pi| = 1 / 30), although the GO quality test is a bet (fixed-n: 135 / 321; anytime: 228 / 563). The verdict never
depended on this number."""
import pytest

from caac.pool_v1.audit import rel_quality_floor, rel_quality_go_p
from caac.pool_v1.report import make_report
from test_pool_v1_rel import cfg, paired   # tests/ is on sys.path (pytest rootdir import)

# values stated in the paper (Sec. 4) and in the v3-11 evidence
EXPECTED = {(0.02, 1, "fixed_n"): 135, (0.02, 30, "fixed_n"): 321, (0.02, 1, "anytime"): 228,
            (0.02, 30, "anytime"): 563, (0.05, 1, "fixed_n"): 53, (0.05, 30, "fixed_n"): 127,
            (0.05, 1, "anytime"): 90, (0.05, 30, "anytime"): 221}


@pytest.mark.parametrize("key", sorted(EXPECTED))
def test_floor_values(key):
    eps, m, mode = key
    assert rel_quality_floor(eps, 0.10 / m, mode) == EXPECTED[key]


@pytest.mark.parametrize("mode", ["fixed_n", "anytime"])
@pytest.mark.parametrize("m", [1, 5, 30])
def test_floor_is_the_first_n_that_passes(mode, m):
    eps, level = 0.02, 0.10 / m
    f = rel_quality_floor(eps, level, mode)
    passes = lambda n: rel_quality_go_p([0] * n, eps, list(range(n)), level, mode) <= level   # noqa: E731
    assert passes(f) and not passes(f - 1)
    assert not any(passes(n) for n in range(2, f))


def test_floor_none_when_eps_zero():
    assert rel_quality_floor(0.0, 0.1, "fixed_n") is None


@pytest.mark.parametrize("mode", ["fixed_n", "anytime"])
def test_report_uses_the_floor_of_the_declared_mode(mode):
    rows, meta = paired(120, flip=0.0, seed=2)
    c = cfg(rel_mode=mode)
    rep = make_report(rows, meta, c)
    m = rep["R2_estimates"]["n_policies"] if "n_policies" in rep["R2_estimates"] else len(rep["R2_estimates"]["all_policies"])
    r4 = rep["R4_break_even"]
    assert r4["minimum_questions_zero_errors"] == rel_quality_floor(c.eps, c.delta / m, mode)
    assert f"the quality test of the {mode} mode" in r4["minimum_note"]
    a = rep["R1_verdict"]["action"]
    if a.get("below_floor"):
        assert any("never disagree" in t for t in a["text"])
        assert not any("even perfect data" in t for t in a["text"])
