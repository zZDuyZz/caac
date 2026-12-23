# C5: the GPU session for the Qwen anchor and X1–X4 — written BEFORE any rental and before any new generation

Date: 2026-11-30. Nothing in the audit code, the lock or the map is changed by this file. It fixes what the GPU
session generates, what each item answers, its hour budget, and the checks run on its output, before they exist.

## 0. What already exists (facts, from CAAC_MASTER §12.7s and the 2a outputs)
- Qwen anchor pools A (Day 2a, 2026-11-20, TAG v4, 1x NVIDIA H200, vLLM 0.32.0, protocol.lock:
  `MT_M=24576 MT_G=8192 MML=25856 GPU=NVIDIA H200 DEC_QS=[--temperature 1.0 --top-p 1.0 --top-k 20 --presence-penalty 2.0]
  DEC_QB=[--temperature 1.0 --top-p 1.0 --top-k 40 --presence-penalty 2.0] MNS=default`):
  MATH-500 (500 questions) and GSM8K test (1319), Qwen3.5-2B greedy + 16 samples, Qwen3.5-9B greedy + 8 samples.
  Archives on the authors' disk: s2_bulk_v4.tar sha256 46856d8e…, s2_outputs_v4.tar.gz sha256 41a91670….
- Seen so far: pool-level accuracy and truncation (2a data-quality summary). No audit, no policy replay, no cost
  leg has been computed on A. A is the Qwen test split of the lock and is audited ONCE, after the tag audit-lock-v3.
- Consequence: the main Qwen result needs NO new GPU time. The ~5 h "Qwen pool" of the old plan was the
  calibration pools of a design that the audit no longer uses.

## 1. Items and decisions
X2 (several draws per question): already in A (16 / 8 draws; vote policies are in the candidate set). No GPU.
X3 (second grader): build_pool grades every completion with Math-Verify (primary) and keeps the legacy rule-based
  grade (`correct_legacy`). Reported on A (after opening) and on B: disagreement rate per pool, and the verdict of
  every Qwen configuration re-audited with the legacy grade as a sensitivity run. No LLM judge. CPU only.
X4 (measured cost, its noise and tail): per-question GPU seconds cannot be attributed under batched generation
  (build_pool records generation seconds per pool). The measured per-question cost is the generated token count.
  Reported on A (after opening) and B: median, p99/median, max/median of tokens per question for each model, and the
  share of tokens in truncated generations; pool-level GPU seconds and tokens/s as measured. CPU only.
X1 (prospective check on fresh questions): the ONLY item that needs GPU. Defined in §2.

## 2. X1
Fresh pools B, same protocol as A (TAG v4; protocol.lock and models.lock identical to 2a; H200; same decoding, caps,
draw counts 16 / 8, seeds as build_pool sets them):
- MATH: `qids/a3_math_test_ex500.txt` — 1000 questions of the MATH test split minus MATH-500 (population 4501,
  seed 0, stratified by subject x level, proportional). Same split and source as A's MATH-500.
- GSM8K: `qids/a3_gsm8k_train_500.txt` — 500 questions of the GSM8K TRAIN split (GSM8K test has no question left).
  Declared limitation: B is a different split from A here.
Question: does the verdict that the audit returns on A hold on questions it has not seen?
Configurations: the Qwen primary configurations of the lock (pair Qwen3.5-2B -> 9B; benchmarks MATH, GSM8K;
measures tokens_params, tokens_lambda1) = 4 configurations, relative claim (eps 0.02, s 0.20, delta 0.10).
Checks, per configuration, fixed now:
- A says GO with policy pi: on B, point estimates of Delta_pi = R_pi - R_big and of the saving. "Holds" iff
  Delta_hat <= eps and saving_hat >= s. Also reported: the audit of pi alone on B (|Pi| = 1, same lock otherwise).
- A says NO-GO: the audit of B alone (full candidate set). "Holds" iff B is not GO.
- A says INCONCLUSIVE: the R4 question count n_R4 (power 0.8). If n_R4 <= |A| + |B|, audit the union A u B with
  the same lock and report whether it is decisive (the report predicted so with probability >= 0.8). Otherwise
  report "not testable with B".
- Reported whatever it shows. Four configurations illustrate; they are not an error rate (the rate comes from the
  simulations and M4).
Order (fixed): (1) lock frozen and tagged audit-lock-v3; (2) GPU session generates B; B archives hashed on download;
(3) A opened, audited, reports and their hashes committed; (4) only then B is converted and the checks above run.

## 3. Budget (estimated from 2a throughput measured on H200 at the same protocol, +10% handling)
2a measured: MATH-500 2B 69.5 min / 500 q, 9B 26.2 min / 500 q; GSM8K 2B 70.0 min / 1319 q, 9B 15.9 min / 1319 q.
- MATH B 1000: 2B 139 min + 9B 52 min = 3.19 h -> 3.5 h
- GSM8K B 500: 2B 26.5 min + 9B 6.0 min = 0.54 h -> 0.6 h
- setup, model download, smoke: 0.75 h (2a measured ~0.6 h)
Total ~4.85 h (~945k VND at 194,830 VND/h, the 2a rental price). Hard ceiling 5.5 h.
Cut order if the run is slower than estimated (checked from the log after 30 min): (1) drop GSM8K B;
(2) stop MATH B at the end of a batch (the qids file is in random order, so a stopped pool is a random subset;
report its size). No other item uses GPU. Nothing is regenerated.

## 4. Script changes needed (to be dry-run on CPU with fake vLLM before any rental; not yet made)
- `SKIP_MATH_TRAIN=1`: s4_a3 generates MATH calibration and GSM8K train pools only.
- `SKIP_HIDDEN=1`: skip s5_hidden.
- restore with the small outputs archive only (protocol.lock, models.lock, markers), without uploading the 574 MB
  bulk archive, so s1_test_pools is skipped and the protocol is enforced against 2a.
- `SKIP_CROSS=1` (exists).
