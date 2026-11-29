# L1 learning curve: how the verdict depends on n on real data — written BEFORE any run (29/11/2026)

Nothing below has been run when this file is hashed.

## Question
How often does the audit reach GO / NO-GO / INCONCLUSIVE as the number of audited questions grows, and how often
does a subsample verdict point the other way from the full-pool verdict?

## Data and scope (fixed now)
- Same configurations, configuration code path and official map as M4 v3-11: the 2,807 relative configurations of
  the 11 pools with n_common >= 1000 (LLMRouterBench, Lurume), map_rel311 (sha256 8b70985c...), code at commit
  1b55451 (user) = a701139 (container mirror), lock draft 301cd7f1...
- Every report is made by the official `make_report` with the official configuration (functions of m4_run.py,
  imported unchanged); only the questions change.
- Sizes n in {100, 1000, 2000}; a size larger than the configuration's question count is skipped (counted).
  R = 10 subsamples per configuration and size, drawn without replacement with random.Random(seed),
  seed = int(sha256("LC|" + config_id + "|" + n + "|" + rep)[:16], 16).
- Sizes 250 and 500 are read from the M4 v3-11 runs (same code, other seeds); the full pool is the map verdict.
- C0: for every configuration the run on all questions must reproduce the map report byte for byte (sha16).
  Any mismatch stops the analysis. (Run BEFORE applying the R4 floor-wording patch: that patch changes report bytes.)

## What is reported (whatever it shows), by n in {100, 250, 500, 1000, 2000, full}
- shares of GO, NO-GO, INCONCLUSIVE over all subsample runs;
- by full-pool verdict class: P(sub GO | full GO), P(sub NO-GO | full NO-GO), P(sub INCONCLUSIVE | full INC.);
- contradictions: P(sub GO | full NO-GO) and P(sub NO-GO | full GO);
- the number of configurations and runs behind each number; configurations share questions, so all rates are
  descriptive (cluster bootstrap over configurations for 95% intervals, 2000 resamples, seed 0).
Prediction written now: P(sub GO | full GO) increases with n; contradictions stay below delta = 0.10 at every n.
No threshold is tuned and nothing is selected.
