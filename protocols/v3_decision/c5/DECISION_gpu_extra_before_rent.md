# C5 (rev.1): the GPU session for the Qwen anchor and X1–X4 — written BEFORE any rental and before any new generation

rev.1 replaces rev.0 (sha256 d7cef3d675b8a10c…, kept as DECISION_gpu_extra_rev0_superseded.md). Replaced the same day,
before any generation, before any rental and before A was opened: rev.0 fixed the size of B in advance; rev.1 sizes B
from A's own reports by the rule in §2, which is the workflow the audit recommends to a practitioner.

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

## 2. X1 (conditional on A's reports, rule fixed now)
When: after (1) the lock is frozen and tagged audit-lock-v3, and (2) A is audited and its reports and hashes are
committed. No question of B exists at that point.
Configurations: the Qwen primary configurations of the lock (pair Qwen3.5-2B -> 9B; MATH-500 and GSM8K test;
measures tokens_params and tokens_lambda1) = 4, relative claim (eps 0.02, s 0.20, delta 0.10).
Per configuration c, from A's report only:
- INCONCLUSIVE and reachable: m_c = `more_questions_needed` of the report (evidence gap, power 0.8).
- GO: m_c = 500.
- NO-GO, or INCONCLUSIVE and unreachable: m_c = 0.
Per benchmark b: m_b = max of m_c over its two configurations.
Fresh question sources and order (fixed now; the order list is written and hashed before the rental):
- MATH: `qids/a3_math_test_ex500.txt` (1000 questions of the MATH test split minus MATH-500, population 4501,
  seed 0, stratified by subject x level). Same split and source as A.
- GSM8K: `qids/a3_gsm8k_train.txt` (1500 questions of the GSM8K TRAIN split; GSM8K test has none left).
  Declared limitation: a different split from A.
- Order inside each list: ascending sha256("caac-c5-x1|" + query_id); B_b = the first m_b questions.
Budget (estimated from 2a, see §3): MATH 0.21 min/question, GSM8K 0.072 min/question (+10% included); setup 0.75 h;
hard ceiling 5.5 h. Allocation: MATH first, then GSM8K. A benchmark is generated only if its whole m_b fits in what
is left; otherwise its configurations are reported "not testable within budget". m_b above the size of its list
counts as not fitting. If every m_b is 0, no GPU is rented.
Same protocol as A for B (TAG v4; protocol.lock identical to 2a; H200; decoding, caps; 16 / 8 draws).
Checks, per configuration, fixed now (run only after B is downloaded and hashed):
- INCONCLUSIVE on A: audit A u B (same lock). Report whether it is decisive, and which verdict. The report on A
  predicted a decisive verdict with probability >= 0.8 at that size.
- GO on A with policy pi: on B, point estimates of Delta_pi = R_pi - R_big and of the saving; "holds" iff
  Delta_hat <= eps and saving_hat >= s. Also the audit of pi alone on B (|Pi| = 1).
- NO-GO on A: no check (nothing generated).
Reported whatever it shows. Four configurations illustrate; they are not an error rate (that comes from the
simulations and M4).

## 3. Budget basis (measured on H200 at the same protocol in 2a)
MATH-500: 2B 69.5 min / 500 q, 9B 26.2 min / 500 q -> 0.191 min/q, +10% = 0.21.
GSM8K: 2B 70.0 min / 1319 q, 9B 15.9 min / 1319 q -> 0.065 min/q, +10% = 0.072.
Largest case: MATH 1000 (3.5 h) + GSM8K 500 (0.6 h) + setup 0.75 h = 4.85 h (~945k VND at 194,830 VND/h).
The authors approve the computed hours before the rental.

## 4. Script changes needed (to be dry-run on CPU with fake vLLM before any rental; not yet made)
- `SKIP_MATH_TRAIN=1`: s4_a3 generates MATH calibration and GSM8K train pools only.
- `SKIP_HIDDEN=1`: skip s5_hidden.
- restore with the small outputs archive only (protocol.lock, models.lock, markers), without uploading the 574 MB
  bulk archive, so s1_test_pools is skipped and the protocol is enforced against 2a.
- `SKIP_CROSS=1` (exists).
- B's qids files (first m_b of the hash order) are passed through the existing `Q_MATH_CAL` / `Q_GSM_TRAIN`;
  a benchmark with m_b = 0 must be skippable (`SKIP_MATH_CAL=1` / `SKIP_GSM_TRAIN=1`).
- These changes are made and dry-run only if some m_b > 0.
