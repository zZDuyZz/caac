# Deviations from the first registered protocol (full log)

One row per change. Before / After / Reason. The paper's table lists only the changes that can alter a verdict or a claim.

## 2-1
- Before: Cut grid: fractions 0.25/0.5 of the cap
- After: + absolute budgets 512,...,32768 tokens
- Reason: With caps of 128k-384k tokens the fractional cuts never act, so on k=1 sources every candidate was "always small".

## 2-2
- Before: LRB cost: USD for all models
- After: USD skipped for 20 locally run 7-9B models; + tokens x activated parameters
- Reason: The source does not say how it priced locally run models (noted before Lock 1 was frozen).

## 2-3
- Before: Lurume cap = requested maximum
- After: cap covers the observed output; largest price counts zero-output rows
- Reason: Cost bound c_max must hold for every row; a row above it stopped the Lock 1 secondary run (data defect).

## 2-4
- Before: R4 empty when no policy passes half A
- After: planning estimate or "unreachable"
- Reason: Criterion (d) was empty under Lock 1; reporting only, verdicts unchanged.

## 2-5
- Before: Answer keys compared as strings
- After: canonical number and wrapper normalisation
- Reason: Equivalent answers were split into different votes (9.4% of Monkey MATH keys).

## 2-6
- Before: swe_bench_verified, tau2_test primary
- After: declared secondary
- Reason: Multi-step agent episodes, not single-turn questions; decided from task structure.

## 2-7
- Before: Monkey tokens estimated (chars/4)
- After: measured with each family's tokenizer where supplied
- Reason: The source has no token counts; a measured count removes an estimate.

## 3-1
- Before: Lock 2: choose on half A, test on half B
- After: no split: every policy on all questions, each leg at delta/|Pi|; cheapest passing policy
- Reason: Half of the data was wasted and near-boundary choices failed on B (simulated GO power 0.21 -> 0.99).

## 3-2
- Before: Lock 2: d in [-c_max, (1-s) c_max]
- After: structural range [-(a_max + s b_max), (1-s) b_max]
- Reason: An escalated question costs its small part plus its big-only cost; checked on every row.

## 3-3
- Before: Lock 2: R4 = risk leg only, about 50% power
- After: evidence gap: both legs, power 0.8, same tests
- Reason: Following the Lock 2 number gave a GO in 4-28% of simulated pilots; the Lock 3 number in 75-84%.

## 3-4
- Before: (none)
- After: certified frontier, supplementary
- Reason: Largest certified saving per alpha; does not enter the verdict.

## 3-5
- Before: claim: R_pi <= alpha (absolute)
- After: main claim relative: R_pi - R_big <= eps = 0.02, paired; absolute kept beside it
- Reason: Big-only errs above alpha in 31/32 primary pairs; all 60 primary NO-GO were such pairs.

## 3-6
- Before: (none)
- After: relative risk leg by betting (chosen by a rule written before simulation); fixed-sequence variant not adopted
- Reason: Mean simulated power 0.041 vs 0 (harm-count) and 0.028 (mix); fixed sequence gained <=0.008.

## 3-7
- Before: (none)
- After: certified saving S* in every report (R1), supplementary
- Reason: A verdict at one s hides how much is certified; GO iff S* >= s in all 12,062 runs; simulated validity <=0.024.

## 3-8
- Before: (none)
- After: action in every report (R1): what to do next, from report fields only
- Reason: Readers must be able to act on INCONCLUSIVE too; no new test, no verdict changes (checked on all runs).

## 3-9 to 3-11
- Before: relative tests as of 3-8
- After: profiler: fixed-n bets (read once) or bets valid at every look (anytime); per-policy cost range
- Reason: The earlier test was valid but less powerful than CLT+Bonferroni; 16 candidates on development data, the chosen ones confirmed on fresh draws (paper, appendix "How the relative tests were chosen").

## 3-12
- Before: R4 minimum of the relative claim: floor of the exact harm-count test
- After: floor of the quality test of the declared mode with no disagreement (D = 0 throughout); action line corrected
- Reason: Wording only: the old number (114 / 283 at eps=0.02, |Pi|=1/30) was not the floor of the tests in use (135 / 321 fixed-n; 228 / 563 anytime), and GO below it is possible when the small model is right where the large one is wrong; no verdict changes.

## 3-13
- Before: R4 evidence gap of the relative claim planned each leg at power 0.8 on the observed pilot; a pilot extended to the planned size reached GO in 56% of 558 development cases (target 0.8)
- After: each leg is planned at power sqrt(0.8) on the pilot moved by 1 standard error against the claim (candidate JS10); verdicts, tests and the lock are unchanged
- Reason: Planning output only. Chosen on 200 development configurations (positions 301-500), confirmed on 300 fresh ones (positions 501-800; design hashed before the run, protocols/v3_decision/r4c/): GO after extension 0.930 (95% CI 0.872 to 0.968) against 0.587 for the old plan; no wrong GO or NO-GO after extension in 3,000 pilots; the median size needed rises from 1,800 to 4,800 questions and fewer pilots have a plan of at most 20,000 questions (129 against 259 of 895 INCONCLUSIVE).

## 3-14
- Before: `caac validate` accepted a pool with no rows (ok, no error)
- After: error E_EMPTY for a pool with no rows; nothing else changes
- Reason: Found by the odd-input suite (protocols/v3_decision/odd/, case A01: the one of 15 reader cases that failed its declared rule). Validator only: no verdict, test, report field or lock change; the lock hash is unchanged (57cb9bb5...).

## 3-15
- Before: the freeze rule of the lock: status "frozen" and the tag audit-lock-v3 before our Qwen test split is opened
- After: the Qwen test split is opened once under the DRAFT lock (hash 57cb9bb5...); the freeze is not made
- Reason: Decision of the author (2026-12-01) not to freeze for now. Code, lock, pair, benchmarks, measures, candidate grid and the decision file (protocols/v3_decision/qwen/DECISION_qwen_before_run.md) were fixed and hashed before any pool was audited. Every Qwen result says "draft lock, not pre-registered". No threshold, grid or code path is changed by this entry.

## 3-16
- Before: `audit3(claim="absolute", rel_mode="anytime")` ran and silently ignored the mode (config files already refused it)
- After: `audit3` raises ValueError for rel_mode "anytime" with the absolute claim; a boundary-size test (tests/test_pool_v1_boundary.py; full run with CAAC_SLOW=1) is added
- Reason: Found by the P2 audit (2026-12-02): a programmatic caller could request an anytime absolute claim, which has no anytime guarantee. Guard and test only: no verdict, test, report field or lock change (lock hash 57cb9bb5... unchanged); every verdict of the existing runs is unchanged.

## 3-17
- Before: the planning bootstrap of the R4 evidence gap (`gap.betting_pass_rate`) added `log1p(lam*x)` to the log wealth; when a resampled d lay below the declared lower end by more than 1/cap, lam*x <= -1 and the value was NaN, so that resample counted as a failure
- After: such a bet leaves the wealth at 0 (log wealth -inf) and the resample counts as a failure for the right reason; every other value is computed exactly as before
- Reason: found by the P5 audit of the planning code (2026-12-02), where 3 of 1,000 sampled configurations raised a RuntimeWarning. Planning only: no verdict, test, report field or lock change (lock hash 57cb9bb5... unchanged).
- Check: the official map (6,031 configurations, 38 pools) was regenerated with the fixed code: 0 verdict differences, 0 R4 differences, map.jsonl sha256 933ee047...3330 and summary.json sha256 cf24e203...e845 identical to `s5/`. The NaN case did not occur in these 6,031 configurations, so no reported number changes.

## Notes
Deviations from the first registered protocol. An ID k-j is change j of Lock k (written vk-j in the lock files): Lock 1 is the registered protocol, Lock 2 the split design, Lock 3 the final design. Changes 2-1 to 2-7 were made after the Lock 1 primary results were seen (80 configurations, 0 GO, 6 INCONCLUSIVE, 74 NO-GO); 3-1 to 3-8 after the Lock 2 results (3-5 to 3-7 also after the first Lock 3 results and the count of big-only errors; 3-7 and 3-8 also after the relative results); 3-9 to 3-11 after the relative map and the baseline comparison (paper, section on the baseline comparison), each selected on development data and confirmed on fresh draws (paper, appendix "How the relative tests were chosen"); 3-12 after the check of the report's predictions (paper, section on the map). The Lock 1 secondary run stopped on the data defect of 2-3 and is not reported. Thresholds (alpha,delta,s,eps), the salt, the candidate grid and the primary pairs are unchanged; the cost test changed only in 3-10 and 3-11. The paper's claims rest on Lock 3 for public sources.

- 2026-12-07: selection-on-same-data simulation rewritten (sel/sel_sim.py: K=20 policies, true excess error 0.05, 1,000 runs per n); numbers differ from the earlier preliminary simulation, whose script was not in the repo. The anytime row of the rules table now uses v311_conf_F2.json (H1). No audit, lock or test code changed.
- 2026-12-23: for anonymous review, the name of the LLM assistant was replaced by a neutral word on one line of each of three registered files: `m4/DECISION_m4_before_run.md`; `m4/DECISION_m4_rerun_before_run.md`; `relative_rounds/v310/DEVIATION_v310_dev_selection.md`. Each hash file keeps the registered hash and adds the new one (two of these files were edited again by the entry below). No rule, number or result changed.
- 2026-12-23: for anonymous review, machine paths of the run environment were shortened to `scratch/...` in `b4/b4_strata.json`, `g1/g1_b3_summary.json`, `odd/results/odd_B_raw.jsonl` (traceback text) and `ua/DECISION_ua_hash.txt`, and to `/path/to/work` in analysis scripts. Values are unchanged; `b4/hash_b4_results.txt` keeps the hash as written and adds the new one, and `support/claims_main.json` checks the new files.
- 2026-12-23: for anonymous review, words saying who approved or ran a step were made to read "the authors", and Vietnamese text (a heading, a log line, a print string of `build_pool.py`, and the six free-text notes of `blind_r1/grades_second.csv`) was translated into English, in 30 files. Grades, rules, numbers and results are unchanged. Where a file was hashed, the hash record keeps the registered hash and adds the new one.
