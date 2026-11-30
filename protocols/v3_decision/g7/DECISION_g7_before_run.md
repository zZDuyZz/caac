# G7: where do M4's wrong statements fall? Margin-stratified M4 — written BEFORE any stratified number

Date: 2026-11-30. M4 v3-11 aggregate results (E1–E4 totals, by n_sub) are already known and published in
`protocols/v3_decision/m4/results/`. NO number stratified by margin has been computed when this file is hashed.
Nothing in the audit, the lock, the map or the M4 runs is changed; this is a new analysis of existing runs.

## Question
M4 uses the full pool as stand-in ground truth. The full pool is itself a sample, so near the claim's boundary its
verdict is uncertain. Where do the subsample statements that did not come true fall: near the boundary or far from it?

## Data (fixed now)
- Runs: M4 v3-11 `m4_runs.jsonl` (2,807 configurations, n_sub in {250, 500}, 10 reps), header commit 1b55451,
  lock 301cd7f1…, C0 mismatches 0.
- Pools: the 11 M4 pools, sha256 equal to the M4 header (22/22 files checked before this file was written).
- Configuration inputs: the official M4 build (`m4_run._build`, same code path as the map) and `replay` of the
  committed code (worktree at a701139, code hashes 16/16 equal to the M4 header).

## Margin (fixed now)
For each configuration, on ALL its questions F, for each candidate policy pi (relative claim, eps = 0.02, s = 0.20):
- quality: D_i = err_pi,i - err_big,i;  z_q(pi, n) = (eps - mean D) / (sd D / sqrt n)
- saving (linear form of the audit): d_i = (1 - s) B_i - C_pi,i;  z_s(pi, n) = mean d / (sd d / sqrt n)
  (sd = population sd over F; if sd = 0 the z is +inf / -inf / 0 by the sign of the numerator)
- policy margin m_pi(n) = min(z_q, z_s): positive = the policy meets both legs by point estimate on F,
  in units of the standard error a subsample of size n would have.
- configuration margin M(n) = max over pi of m_pi(n). For E3 the chosen policy's own margin m_chosen(n) is used.
- n = the subsample size of the run (250 or 500).
Strata of the margin: (-inf, -3], (-3, -1], (-1, 1), [1, 3), [3, inf).

## What is reported (whatever it shows), by stratum, for n_sub = 250, 500 and both
- number of configurations and of runs; share of subsample verdicts GO / NO-GO / INCONCLUSIVE;
- E1 reachable -> GO among checkable; E2 unreachable -> full GO; E4 NO-GO -> full GO (stratum of M(n));
- E3 subsample GO -> held-out point violation and clear violation (stratum of m_chosen(n));
- cluster (configuration) bootstrap 95% CI, 2000 resamples, random.Random(0), as in M4.
- Sensitivity: the same table restricted to configurations with |F| >= 3000 (larger stand-in truth), if any.

## Predictions written now
- Subsample GO runs and E3 point violations concentrate in |M| < 1 and [1, 3); GO in M <= -1 is rare.
- E1 is lowest near the boundary (|M| < 1) and highest for M >= 3.
- A clear E3 violation (one in total) is expected in |m| < 1. Any clear violation with m_chosen >= 3 is reported
  as such and investigated, not explained away.

## Use
Descriptive. Supports the paper's statement that M4 errors sit near the boundary, where the stand-in truth itself
is uncertain. It does not change any verdict, threshold or reading of M4.
