# Study B: confirmatory audit on one new model pair (Phi-4-mini -> Phi-4) (written and hashed before any generation)

Lock: `protocols/audit_lock_v3.json`, status draft, hash 57cb9bb53e9d8147f5aaccb2bf834f46377cf91a83c79b7cf51148138c2716a2 (unchanged; if it is
frozen before the run, the frozen hash is quoted in the results). Pair: `MODEL_SELECTION.md` (the second drawn pair, Gemma, is not run, for cost).

## Questions
Q1 Does the certificate behave as specified on pairs it was never tuned on: how often GO, NO-GO, INCONCLUSIVE?
Q2 Does the naive point-estimate rule say GO where the audit does not (criterion b of the lock)?
Q3 Held-out coverage: when the audit says GO, does the certified claim (relative error <= 0.02, saving >= 0.20) hold on questions the audit never saw?

## Data
Benchmarks: GSM8K test (1,319), MATH-500 (500), ARC-Challenge test (1,172; multiple choice, answer = option letter). All three have loaders and graders in the repo (`build_pool.py --dataset gsm8k|math500|arc_challenge`); no new benchmark code is written.
Per model: greedy + 8 samples (temperature 1.0, top_p 1.0, max new tokens 8,192 GSM8K / 16,384 MATH-500 / 2,048 ARC-Challenge, no thinking mode,
the same prompt template and vLLM settings for every model, recorded in `run_header.json`). Grader: Math-Verify (GSM8K, MATH-500); exact
option letter (ARC-Challenge). Questions are split once by seed 20261202 into audit half H1 and validation half H2 (stratified by order only).

## Analysis (fixed)
Official path: `python -m caac.pool_v1.crossmap POOL --lock protocols/audit_lock_v3.json --tier primary --claim relative` on H1; policies, grids,
sensitivity cells and thresholds exactly as the lock (k in {1,2,4,8}, tau in {0.5,0.75,1}, cuts from the lock; eps 0.02, s 0.20, delta 0.10,
fixed_n). Cost: tokens with lambda = parameter ratio (Phi 14.7/3.8 = 3.9) and tokens with lambda 1.
3 pools x 2 measures = 6 configurations. No policy, grid or threshold is changed after generation. Every verdict is reported, including INCONCLUSIVE.
If a pool needs more questions (R4), we report the number and do not add questions.
Validation (Q3): for each GO configuration, the chosen policy is replayed on H2; we report its error difference and saving with exact 90% intervals
and state whether the claim holds. Absolute claim is reported as secondary.

## Predictions (written now)
P1 At least one configuration is GO and at least one is NO-GO. P2 The naive rule says GO in more configurations than the audit does.
P3 No GO configuration fails Q3 (certified claim violated on H2). P4 With lambda 1 no configuration is GO (small models write at least as many tokens as large ones in Qwen3.5; we expect the same).
A failed prediction is reported as it is. Not a claim of generality: one pair, three benchmarks, one provider-free setup.

## Cost and stop rules
Generation on a rented 48 GB+ GPU (about 4-8 USD estimated), cap set by the author. A cap on spend is fixed in the approval message.
If the cap is reached the unfinished pools are reported as not run.

## Files that run the study (hashed in HASHES.txt before generation)
`audit_lock_v3_studyB.json` (+ `DEVIATION_B1.md`, `diff_lock.py`): the lock copy with the two pairs and their parameter counts; `run_gen.sh`: generation; `run_on_rented_gpu.sh`: environment (vLLM 0.32.0, as Day 2a) and the two runs;
`build_b.py`: pools and the H1/H2 split; audit: `python -m caac.pool_v1.crossmap OUT/H1 --lock protocols/v3_decision/confirm_b/audit_lock_v3_studyB.json --tier primary --claim relative`
(pool names `phi_*`). The H2 replay script is written before H1 is audited and added to HASHES.txt first.
