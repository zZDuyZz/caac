# ODD: odd inputs — written BEFORE any run

Date: 2026-12-01. Nothing below has been run when this file is hashed. Code: repository commit 25b77a5 content
(lock v3-13, draft, hash 57cb9bb53e9d...). Nothing in `src/` or the lock is changed by this study.

## Question

Does the pool reader/validator and the official audit path behave as declared on unusual inputs: odd encodings,
degenerate data, extreme costs, missing fields, duplicated questions? Where the truth is known by construction, do the
verdicts respect it? Three parts, all on CPU.

## Part A: reading and validating (15 cases, expected outcome declared)

ok = accepted without error; a code = that error code must appear; handled = rejected (not ok) or a clean ValueError, never another traceback.
A01 empty rows: handled. A02 duplicate (qid, model, draw): E_DUP. A03 negative cost: E_NEG. A04 correct = "maybe": E_PARSE.
A05 correct written as true / 1 / 1.0 / "yes" / "true" / "1" / "True" / false / 0 / "no": ok. A06 question ids with unicode, tabs,
quotes, 400 characters: ok, and the report equals that of the plain ids. A07 meta.json missing: E_META. A08 unequal draws between models: ok.
A09 a question in two splits: E_LEAK. A10 the same data as CSV and as JSONL: ok and equal report hash. A11 an unknown extra field: ok.
A12 a row without qid: E_PARSE. A13 split value "validation": E_SPLIT. A14 draw = 0.5: E_PARSE. A15 a model with one question: ok.

## Part B: synthetic pools with known truth (18 cases, 100 replicates each, n = 1000 unless stated)

Pair: Qwen3-8B (small) and qwen3-235b-a22b-2507 (big) of the lock; official path of `crossmap.run` for every cost measure
available. Correctness is nested (a question is answered correctly by a model with probability p, same latent draw for both),
so the truth is the difference of the p. Tokens: small about 300, big about 1000, prompt 100; price 1e-7 and 5e-6 per token.
Default p small = p big = 0.8 (the small model is as good and costs about a third).
B01 default. B02 both always correct. B03 both always wrong. B04 small always wrong, big always right. B05 same tokens (no saving).
B06 small model with 0 tokens and 0 cost. B07 log-normal tokens (sigma 2.5). B08 constant tokens (zero cost variance).
B09 big worse (0.9 vs 0.7). B10 p small 0.5 vs big 0.9. B11 n = 30. B12 n = 100. B13 small 16 draws, big 1, no answer keys.
B14 every row finish = "length". B15 one group per question. B16 big answered a random 70% of the questions.
B17 10% of the rows without cost_usd. B18 no prompt tokens.
Declared pass rules (per case, over the 100 replicates and every cost measure produced):
- never_go (B04, B05, B10: truth infeasible by construction): observed GO rate <= 0.10 = delta, and no exception. Expected: 0.
- go_rate_min (B01, B02, B08, B09, B13, B16: truth clearly feasible): GO rate >= 0.5 for at least one cost measure, no exception.
- no_exception (all others): no exception; the verdicts are reported as they are (B03 and B06 may legitimately be GO or INCONCLUSIVE; B11 is expected to be "not audited" because n < n_min = 100).
A failed rule is reported as a finding, not as a reason to change a rule.

## Part C: metamorphic changes of real configurations (24 configurations)

The 24 configurations are the first 24 of the 2,807 M4 configurations (primary and secondary) ordered by sha256("odd|" + config id).
C0: the base report reproduces the map report byte for byte (counted).
C1 shuffle the rows: report hash identical. C2 rename every question id by a hash: verdict, chosen policy, questions needed and
certified saving identical. C3 multiply every cost_usd by 1000 (usd measures only): same four fields. C4 add a third model: same four fields.
C5 duplicate every question under a new id: descriptive only (questions are assumed independent; the check shows how much certainty
duplicates add; reported, not judged).

## Reporting

Everything is reported, passes and failures, with counts. A failure in Part A or C or a crash in B is a finding about the tool and is shown
to the authors before anything is changed. No change of `src/` or the lock without the authors' approval and a deviations entry.
Limits: synthetic pools are ours; Part B shows no crash and the right direction at clear cases, not calibration (calibration is in the
simulation of Section 6).

## Disclosure

The script `odd_suite.py` was written before this file was hashed; its sha256 is in `DECISION_odd_hash.txt`. After hashing, a smoke of the
harness (2 replicates per case) will be run to fix errors of the harness itself; any change after that is limited to the harness and is listed
in the results README.
