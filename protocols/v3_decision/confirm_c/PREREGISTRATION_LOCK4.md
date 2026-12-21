# Lock 4: GSM8K-train confirmation of the Phi pair at eps 0.05

Written before any generation. Files listed in HASHES.txt are hashed and committed (tag `lock4-freeze`) before the GPU run.

## What is tested
Whether the exploratory GO seen on Study B H1 (GSM8K test half, n=659, Phi-4-mini-instruct to Phi-4, tokens_params, lambda 3.87, eps 0.05, S* 24%) holds on fresh questions.

## Fixed in advance
- Pair: Phi-4-mini-instruct (small, 3.8B) and phi-4 (big, 14.7B). Same models as Study B (MODEL_SELECTION.md).
- Questions: 2,000 GSM8K-train ids drawn with `random.Random(20261221)` from the 5,973 train ids not used in the A3 calibration (`qids/a3_gsm8k_train.txt`); list in `qids_lock4_gsm8k_train_2000.txt`.
- Decoding: greedy plus 8 samples at temperature 1.0, top_p 1.0, max new tokens 8,192, no thinking mode, Math-Verify 0.9.0 grader, vLLM 0.32.0. Script `run_gen_lock4.sh` (setup: `run_on_rented_gpu_lock4.sh`). It can run the two models in parallel on two GPUs or one after the other on one GPU; questions, decoding and per-sample seeds are identical in both modes, only the wall time differs. The GPU type is recorded in `lock4_env.txt`.
- Lock: `audit_lock_v3_lock4.json` = Study B lock with `audit.eps` 0.02 to 0.05 (`diff_lock4.py` checks this). s 0.20, delta 0.10, 50 policies, salt, tests unchanged.
- Primary configuration: relative claim, tokens_params (lambda 14.7/3.8 = 3.87). tokens_lambda1 reported as secondary.
- Analysis: `python -m caac.pool_v1.crossmap POOL --lock ...lock4.json --tier primary --claim relative`, all 2,000 questions, one opening. Curve on nested prefixes n = 250, 500, 1000, 2000 of the seeded order.
- Predictions: `predictions_lock4.json` (hashed).

## Declared limits
- eps 0.05 differs from the Study B lock (0.02) and was chosen after seeing H1: this is a confirmation of an exploratory cell, not a fully blind test.
- GSM8K-train may overlap with the training data of the Phi models. Contamination can only make the small model look better; reported as a limit, and the Study B test-split result is shown beside it.
- Grader noise: Math-Verify only. The Platinum re-grade is a separate sensitivity table and does not change the verdict.
- Any result, GO or not, is reported as it comes. No threshold, policy or question changes after the first look.

## Not in the lock (waiting for approval)
Noise margins and reading procedure: see `NOISE_FIELDS_PROPOSED.md`. They are not part of this lock unless approved before the tag.
