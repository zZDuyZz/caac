# The Qwen3.5-2B / 9B audit (S7): the one opening of our test split — written BEFORE any pool is built or audited

Date: 2026-12-01 (rev.1: replaces rev.0, sha256 0bc78be3..., kept as DECISION_qwen_rev0_superseded.md; changed only P5, whose stated reason was wrong; made before any pool was built). Code: the commit pushed as a650736 plus the validator change of deviation 3-14 (`E_EMPTY`; validator only, no effect on a
non-empty pool). Lock: `protocols/audit_lock_v3.json`, status **draft**, hash 57cb9bb53e9d8147f5aaccb2bf834f46377cf91a83c79b7cf51148138c2716a2.
The lock's freeze rule (frozen and tagged before this split is opened) is **not** met: the author decided not to freeze (2026-12-01). The
opening therefore takes place under a draft lock, and every output of this study says "draft lock, hash 57cb9bb5..., not pre-registered"
(deviation 3-15 in `deviations.md`). What remains true: the code, the lock, the pair, the benchmarks, the measures, the candidate grid and this
file are fixed and hashed before anything is audited, and the split is opened once.

## Data (fixed now)
Day 2a pools (TAG v4, 1x H200, vLLM 0.32.0, protocol.lock sha256 6018550b...): `math500_qs`, `math500_qb`, `gsm8k_qs`, `gsm8k_qb` (.jsonl.gz),
sha256 in `pool_files_sha256.txt`; they are the files of `s2_outputs_v4.tar.gz` (sha256 41a91670...af99, matches the value recorded on
2026-11-21). Qwen3.5-2B: greedy + 16 samples; Qwen3.5-9B: greedy + 8 samples; MATH-500 (500 questions), GSM8K test (1,319). Thinking off;
2B decoding top_k 20, 9B top_k 40, temperature 1.0, presence penalty 2.0 (as the protocol lock records); caps MATH 24,576, GSM8K 8,192 tokens.
Grades: the pool's primary grader (Math-Verify), as recorded; no regrading, no rule for `</think>` or truncation is chosen on this split.
Seen before this file: only the descriptive pool summary of 2a (accuracy, truncation, tokens per greedy answer, think-marker counts,
determinism check; `s2_summary.md`). No policy replay, no cost leg, no verdict and no per-question correctness table has been computed.

## What is run (fixed now)
- Pools `qwen_math500`, `qwen_gsm8k` (source `qwen`), one pair: Qwen3.5-2B -> Qwen3.5-9B (the lock's primary pair); questions both answered.
  Adapter: `research_pool` mapping (draw 0 = greedy, draws 1.. = samples; answer keys = label-free answer classes), model names as the lock
  writes them, split "test"; caps from the protocol lock; no prices (cost is tokens).
- Measures: `tokens_params` (lambda = 9/2 = 4.5, the lock's nominal parameter counts) and `tokens_lambda1`. GPU seconds are not attributable
  per question under batched generation and are not used (C5 rev.1, X4).
- Claims: relative (main; eps 0.02, s 0.20, delta 0.10, design v3, mode fixed_n) and absolute (alpha 0.10), each by the official
  `python -m caac.pool_v1.crossmap ... --tier primary` path with the lock's own policy grid (k in {1,2,4,8} up to the draws every question has,
  tau, cuts from the lock). 4 primary configurations per claim; the sensitivity grid of the lock is run beside the main cell. Every report,
  with its sha256, is kept.
- Sensitivity X3: the same configurations re-audited with the legacy rule-based grade instead of Math-Verify (pool otherwise identical).
- X4: per model and pool, median, p99/median and max/median of tokens per question, share of tokens in truncated generations (descriptive).
- C5 rule (hashed 2026-11-30, `protocols/v3_decision/c5/`): after this audit m_b is computed from the reports; if some m_b > 0 the GPU
  question (X1) goes to the author with the hours; otherwise nothing is rented.
- Also recorded: the naive point-estimate verdict, `validate` of each pool (level, issues), the questions needed (R4) for INCONCLUSIVE.

## Predictions written now (informed only by the descriptive summary above)
P1 Both pools pass `validate` without an error. P2 No configuration raises an exception. P3 With `tokens_lambda1` neither pool is GO for
the relative claim: on both pools the 2B model writes more tokens per greedy answer than the 9B (GSM8K 797 vs 451, MATH-500 4,578 vs 1,801), so
no policy can save 20% in raw tokens. P4 With `tokens_params` at least one of the two pools is GO or INCONCLUSIVE-reachable; we do not predict
which. P5 (no prediction) The absolute claim can be GO here, because the 9B alone is under 10% error on both pools (greedy 3.0% on MATH-500, 4.6% on GSM8K, from the descriptive summary); we do not predict its verdicts.
A failed prediction is reported as it is. Verdicts are reported whatever they are, including NO-GO everywhere.

## Readings fixed now
GO: the report's certified saving S* is quoted with its policy and the number of configurations tried (4 + 4); INCONCLUSIVE: the questions
needed, as the report states; NO-GO: the report's rejecting leg. Not a pre-registration; one pair, two benchmarks, one provider-free setup.
