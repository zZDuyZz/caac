# Lock 4 analysis, rebuilt with Math-Verify (2026-12-22)
The first analysis (`../confirm_c_analysis`) was built on a machine where Math-Verify was not installed. The pool adapter then groups votes by the
answer string, so "50" and "50.00" count as different votes: 732 of 36,000 answer keys differ. Correctness grades, tokens, questions, lock and code
are the same. The lock registers Math-Verify 0.9.0, so this rebuild is the analysis the paper reports; the first one is kept as it was.

| questions | first build | this build |
|---|---|---|
| 250 | INCONCLUSIVE (plan 1,100) | INCONCLUSIVE (plan 1,100) |
| 500 | GO, S* 22% | GO, S* 24% |
| 1,000 | GO, S* 28% | GO, S* 30% |
| 2,000 | GO, S* 30%, 95 errors vs 87 | GO, S* 32%, 96 errors vs 87 |
| 2,000, lambda 1 | NO-GO | NO-GO |

All five predictions hold in both builds. `predictions_lock4.json` quotes 0.24 for the H1 cell; with Math-Verify grouping it is 0.26.
Check before building a pool: `python -c "import math_verify"` must succeed (pip install math-verify==0.9.0).
