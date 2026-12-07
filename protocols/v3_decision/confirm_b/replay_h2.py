"""Study B validation (Q3): replay the policy chosen on H1 on the held-out half H2.

Written and hashed BEFORE H1 is audited (HASHES.txt). Nothing here depends on H1 data
except the policy name each GO configuration chose.

  python replay_h2.py H1_OUT H2_POOLS --lock audit_lock_v3_studyB.json --out H2_OUT

H1_OUT   the folder written by  python -m caac.pool_v1.crossmap H1 ... --claim relative --out H1_OUT
H2_POOLS the folder with the H2 pools (same pool names as H1)
For every line of H1_OUT/map.jsonl whose verdict is GO, the configuration (pool, pair,
cost measure) is rebuilt exactly as crossmap builds it, now on H2, and the chosen policy is
replayed. Nothing is chosen, tuned or re-selected on H2; INCONCLUSIVE and NO-GO lines are
listed as "not replayed". Policy grid, eps, s, delta and the cost bound come from the lock.

Reported per GO configuration (n = questions of H2):
  relative claim (main)   Delta = R_policy - R_big, paired per question (D in {-1,0,1}).
      point estimate and a two-sided 90% interval, exact conditional: with m discordant questions out of n
      and h of them harmful, E[D] = theta (2 pi - 1) with theta = P(D != 0) and pi = P(D = 1 | D != 0);
      theta gets a Clopper-Pearson interval at total error 1e-4 (the Berger-Boos term of the audit),
      pi a Clopper-Pearson interval at 5% per side (minus that term); the interval of E[D] is the range of
      theta (2 pi - 1) over the box (union bound: each side misses with probability <= 5%).
  saving                  1 - sum(C)/sum(B): point estimate and two 90% intervals.
      (a) guaranteed: inverts the audit's two cost tests by betting (finite-sample valid; it uses only the
          structural cost range, so it is wide at these n);
      (b) bootstrap: 10,000 paired resamples of the questions (seed 20261202), percentile 5% / 95%
          (not exact; descriptive). The decision rule for the saving uses (b); (a) is reported beside it.
  absolute claim (secondary)  risk of the policy on served questions, Clopper-Pearson 90%.
Decision rule, fixed here: the claim "Delta <= eps" is
      SUPPORTED     if the upper end of the Delta interval is <= eps;
      VIOLATED      if the lower end of the Delta interval is > eps  (the data exclude the claim);
      NOT DECIDED   otherwise (point estimate may still be on either side).
  the claim "saving >= s" in the same way on the bootstrap interval (SUPPORTED: lower end >= s;
  VIOLATED: upper end < s).
  Q3 / P3 "fails" only if a GO configuration is VIOLATED on either claim. Point estimates are always shown.
Output: H2_OUT/validation_h2.json and validation_h2.md (all numbers, all configurations).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

from caac.pool_v1.audit import GAMMA_XC, AuditInput, _betting_p, _cp_lower, _cp_upper, test_order
from caac.pool_v1.config import config_from_dict
from caac.pool_v1.crossmap import check_config_against_lock, common_questions, measures_for, policy_grid
from caac.pool_v1.io import load_pool_v1
from caac.pool_v1.lock import lock_hash, load_lock
from caac.pool_v1.replay import replay
from caac.pool_v1.report import clopper_pearson

ONE_SIDED = 0.05          # two-sided 90% = two one-sided tests at 5%


def _bisect(f, lo, hi, it=50):
    """f(lo) False, f(hi) True assumed; returns the boundary."""
    for _ in range(it):
        mid = (lo + hi) / 2
        if f(mid):
            hi = mid
        else:
            lo = mid
    return hi


def delta_interval(D: list[int]) -> tuple[float, float]:
    """Exact conditional 90% interval of E[D] (see the module docstring)."""
    n = len(D)
    h = sum(1 for v in D if v > 0)
    m = h + sum(1 for v in D if v < 0)
    th_lo = _cp_lower(m, n, GAMMA_XC / 2)
    th_hi = _cp_upper(m, n, GAMMA_XC / 2)
    if m == 0:
        return -th_hi, th_hi
    g = ONE_SIDED - GAMMA_XC
    pi_lo, pi_hi = _cp_lower(h, m, g), _cp_upper(h, m, g)
    hi = th_hi * (2 * pi_hi - 1) if 2 * pi_hi - 1 >= 0 else th_lo * (2 * pi_hi - 1)
    lo = th_lo * (2 * pi_lo - 1) if 2 * pi_lo - 1 >= 0 else th_hi * (2 * pi_lo - 1)
    return lo, hi


def bootstrap_saving(inp: AuditInput, p, B: int = 10000, seed: int = 20261202) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(inp.qids)
    bc, pc = inp.big_cost, p.cost
    vals = []
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        sb = sum(bc[i] for i in idx)
        sc = sum(pc[i] for i in idx)
        vals.append(1.0 - sc / sb)
    vals.sort()
    return vals[int(0.05 * B)], vals[int(0.95 * B) - 1]


def saving_interval(inp: AuditInput, p, order) -> tuple[float | None, float | None]:
    """90% interval of the saving of one policy from the audit's two betting cost tests."""
    n = len(inp.qids)
    cap = p.small_cap if p.small_cap is not None else inp.small_max

    def d_of(sv):
        return [(1.0 - sv) * inp.big_cost[i] - p.cost[i] for i in range(n)]

    def rng(sv):
        return -(cap + max(sv, 0.0) * inp.big_max), (1.0 - sv) * inp.big_max

    def p_go(sv):                          # small = evidence saving > sv
        lo, hi = rng(sv)
        return _betting_p(d_of(sv), lo, hi, order)

    def p_ng(sv):                          # small = evidence saving < sv
        lo, hi = rng(sv)
        return _betting_p([-v for v in d_of(sv)], -hi, -lo, order)

    lo = None
    if p_go(-0.99) <= ONE_SIDED:
        lo = _bisect(lambda s_: p_go(s_) > ONE_SIDED, -0.99, 0.99)
    hi = None
    if p_ng(0.99) <= ONE_SIDED:
        hi = _bisect(lambda s_: p_ng(s_) <= ONE_SIDED, -0.99, 0.99)
    return lo, hi


def verdict_le(lo, hi, bound):             # claim: quantity <= bound
    if hi is not None and hi <= bound:
        return "SUPPORTED"
    if lo is not None and lo > bound:
        return "VIOLATED"
    return "NOT DECIDED"


def verdict_ge(lo, hi, bound):             # claim: quantity >= bound
    if lo is not None and lo >= bound:
        return "SUPPORTED"
    if hi is not None and hi < bound:
        return "VIOLATED"
    return "NOT DECIDED"


def r6(x):
    return None if x is None else round(float(x), 6)


def validate_one(line: dict, pools_dir: Path, lock_path: Path, L: dict) -> dict:
    a = L["audit"]
    d = pools_dir / line["pool"]
    rows, rerr, meta, merr = load_pool_v1(d)
    if rerr or merr or meta is None:
        raise ValueError(f"{line['pool']}: unreadable H2 pool: {(rerr or merr)[:1]}")
    pair = {"small": line["small"], "big": line["big"]}
    q = common_questions(rows, pair["small"], pair["big"])
    sub = [r for r in rows if r.model in (pair["small"], pair["big"]) and r.qid in q]
    grid = policy_grid(sub, meta, pair, L)
    ms = next((m for m in measures_for(line["pool"], sub, meta, pair, L) if m["name"] == line["measure"]), None)
    if ms is None:
        raise ValueError(f"{line['pool']}: measure {line['measure']} not available on H2")
    cfg = config_from_dict({"small": pair["small"], "big": pair["big"], "alpha": a["alpha"], "delta": a["delta"],
                            "s": a["s"], "salt": a["salt"], "cost_test": a["cost_test"], "cost": ms["cost"],
                            "policies": grid, "design": a.get("design", "v2"), "claim": "relative",
                            "eps": a["eps"]})
    bad = check_config_against_lock(cfg, lock_path, caps=meta.caps)
    if bad:
        raise ValueError(f"{line['pool']}: config outside the lock: {bad}")
    rr = replay(sub, meta, cfg)
    inp = rr.audit_input
    chosen = line["chosen"]
    names = [p.name for p in inp.policies]
    if chosen not in names:
        raise ValueError(f"{line['pool']}: chosen policy {chosen} is not in the H2 policy set")
    p = inp.policies[names.index(chosen)]
    n = len(inp.qids)
    D = [int(bool(p.error[i])) - int(bool(inp.big_error[i])) for i in range(n)]
    dh = sum(D) / n
    B, C = sum(inp.big_cost), sum(p.cost)
    sav = 1.0 - C / B
    dlo, dhi = delta_interval(D)
    order = test_order(inp.qids, cfg.salt, False)
    glo, ghi = saving_interval(inp, p, order)
    slo, shi = bootstrap_saving(inp, p)
    sv, er = sum(p.served), sum(p.error)
    rlo, rhi = clopper_pearson(er, sv, 0.90) if sv else (None, None)
    rel_v = verdict_le(dlo, dhi, cfg.eps)
    sav_v = verdict_ge(slo, shi, cfg.s)
    abs_risk = er / sv if sv else None
    return {
        "pool": line["pool"], "small": pair["small"], "big": pair["big"], "measure": line["measure"],
        "policy": chosen, "n_h2": n, "h1_report_sha16": line.get("report_sha16"),
        "relative": {"eps": cfg.eps, "big_only_error": r6(sum(bool(x) for x in inp.big_error) / n),
                     "policy_error_over_all": r6(sum(bool(x) for x in p.error) / n),
                     "delta_hat": r6(dh), "interval90": [r6(dlo), r6(dhi)],
                     "harm_only": sum(1 for v in D if v > 0), "benefit_only": sum(1 for v in D if v < 0),
                     "claim_delta_le_eps": rel_v, "point_estimate_ok": dh <= cfg.eps},
        "saving": {"s": cfg.s, "saving_hat": r6(sav), "interval90_bootstrap": [r6(slo), r6(shi)],
                   "interval90_guaranteed_betting": [r6(glo), r6(ghi)],
                   "claim_saving_ge_s": sav_v, "point_estimate_ok": sav >= cfg.s},
        "absolute_secondary": {"alpha": cfg.alpha, "served": sv, "errors": er, "risk": r6(abs_risk),
                               "risk_interval90_clopper_pearson": [r6(rlo), r6(rhi)],
                               "coverage": r6(sv / n),
                               "risk_point_le_alpha": (abs_risk <= cfg.alpha) if abs_risk is not None else None},
        "q3_fails": rel_v == "VIOLATED" or sav_v == "VIOLATED",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="replay_h2")
    ap.add_argument("h1_out")
    ap.add_argument("h2_pools")
    ap.add_argument("--lock", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    L = load_lock(a.lock)
    lh = lock_hash(a.lock)
    h1 = Path(a.h1_out)
    lines = [json.loads(x) for x in (h1 / "map.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    summ = json.loads((h1 / "summary.json").read_text(encoding="utf-8"))
    if summ.get("lock_hash") != lh:
        raise SystemExit(f"lock hash differs: H1 audit used {summ.get('lock_hash')}, now {lh}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res, skipped = [], []
    for ln in lines:
        if ln["verdict"] == "GO":
            res.append(validate_one(ln, Path(a.h2_pools), Path(a.lock), L))
        else:
            skipped.append({"pool": ln["pool"], "measure": ln["measure"], "verdict": ln["verdict"],
                            "reason": "not replayed: only GO configurations are validated"})
    doc = {"lock_hash": lh, "h1_out": str(h1),
           "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "decision_rule": __doc__.split("Decision rule, fixed here:")[1].split("Output:")[0].strip(),
           "validated": res, "not_replayed": skipped,
           "n_go": len(res), "n_q3_fail": sum(1 for r in res if r["q3_fails"])}
    (out / "validation_h2.json").write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n",
                                            encoding="utf-8", newline="\n")
    md = ["# Study B validation on H2", "",
          f"GO configurations: {len(res)}; Q3 failures (claim violated on H2): {doc['n_q3_fail']}", ""]
    for r in res:
        rl, sv, ab = r["relative"], r["saving"], r["absolute_secondary"]
        md += [f"## {r['pool']} / {r['measure']}  (n = {r['n_h2']}, policy {r['policy']})",
               f"- Delta = {rl['delta_hat']} (90% {rl['interval90']}), eps = {rl['eps']}: {rl['claim_delta_le_eps']}",
               f"- saving = {sv['saving_hat']} (90% bootstrap {sv['interval90_bootstrap']}; guaranteed {sv['interval90_guaranteed_betting']}), s = {sv['s']}: {sv['claim_saving_ge_s']}",
               f"- absolute (secondary): risk {ab['risk']} on {ab['served']} served, "
               f"90% CP {ab['risk_interval90_clopper_pearson']}, alpha {ab['alpha']}", ""]
    for s_ in skipped:
        md.append(f"- {s_['pool']} / {s_['measure']}: {s_['verdict']} (not replayed)")
    (out / "validation_h2.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"n_go": len(res), "n_q3_fail": doc["n_q3_fail"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
