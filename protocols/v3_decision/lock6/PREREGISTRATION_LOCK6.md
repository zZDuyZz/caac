# Lock 6: a three-model vote outside mathematics, on outcomes not yet read

Written 2026-12-22, before any reference answer was compared with a response. The files in HASHES.txt are committed under the tag `lock6-freeze` and
pushed first; the build with `--open` runs only after the tag is public. One opening.

## Why
The two registered GO so far use GSM8K training questions. This lock asks the main claim on a benchmark that is not mathematics, that none of the earlier
registered runs used, and with a grade (a letter) that leaves less room for the grading error found after Lock 5.

## Claim
Relative claim at the paper's main cell: eps 0.02, s 0.20, delta 0.10, fixed-n mode. Thresholds, tests, salt and code are those of
`audit_lock_v3.json`. The lock differs in the source, the pair and the policy grid.

## Data
MMLU-Pro official model outputs, github.com/TIGER-AI-Lab/MMLU-Pro at commit f418b11, folder eval_results (5-shot, chain of thought, one answer per model).
- Small system `cheap-trio`: draw 0 = gemini-1.5-flash-002, draw 1 = gpt-4o-mini, draw 2 = deepseek-chat-v2_5. Large model: gpt-4o-2024-08-06.
- Questions: those present with the same text and options in all four files (20 missing in a file, 6 with differing text are dropped), without the subject `math`
  (1,347), and one question (lowest id) per shared opening of 120 characters, because questions on one passage are not independent (582 dropped). n = 10,077 in 13 subjects.
- Policies (7): k = 1 (flash alone); k = 2 and k = 3 at vote share 0.5, 0.75 and 1. Vote share 0.75 and 1 mean that all k letters agree; k = 3 at 0.5 is two of three.
- Grade: the last "answer is (X)" of the response equals the reference letter; the same rule for all four models; a response without a letter is wrong and casts no vote. The last match is used
  because the target question comes last in the 5-shot prompt. The files' own `pred` is not used.
- Cost: estimated USD, characters/4 as tokens, question and options as input, list prices of autumn 2024 per million input/output tokens: flash 0.075/0.30, 4o-mini 0.15/0.60,
  deepseek 0.14/0.28, gpt-4o 2.50/10.00. Hard caps 0.006 USD (three cheap calls) and 0.06 USD (one large call).

## What was known when this was written
- Response texts and quantities that need no reference answer. The three cheap models agree on 56.1% of the questions, and on 3.7% of all questions they agree on a letter that differs from GPT-4o's; for
  two agreeing models 65.5% and 7.4%; for two of three 86.9% and 16.1%. Estimated savings 42%, 54% and 75%. The models were chosen on these numbers and on price, so the saving leg is not blind,
  and the disagreement of 3.7% bounds the excess error of the unanimous policy by 3.7 points.
- A letter is missing in 116 responses of GPT-4o (1.2%).
- Overall accuracies of such models on MMLU-Pro are published (the repository's README lists GPT-4o at 72.55). Which model is right when they differ was not computed.
- MMLU-Pro answers of other models were audited earlier in the public map, with other pairs and policies.
- The pipeline was run once end to end on synthetic labels.

## Predictions
- P1: the verdict is GO.
- P2: the unanimous policy (k = 3, vote share 0.75 or 1) errs at most 1 point more than GPT-4o (point estimate).
- P3: if GO, S* is at least 0.38.
- P4: flash alone errs more than 2 points more than GPT-4o and is rejected.
- P5: two of three (k = 3 at 0.5) errs more than the unanimous policy.
Normal approximation of the power for the unanimous policy: above 0.95 at an excess of 1 point, about 0.7 at 1.5 points.

## Secondary analyses, declared now (they never change the verdict)
Same lock file, other pools (build6.py, last argument):
- S1 `big_lenient`: a GPT-4o response without a letter counts as right. This is the grading error most dangerous to a GO.
- S2 `official`: letters extracted by the benchmark's own level-2 rule, without its random guess.
- S3 `prefix2000`: 2,000 input tokens added to every call, as if the few-shot examples were sent.
- S4 `all12k`: all 12,006 common questions, with math and without removing shared openings.
- S5 (analyse6.py, descriptive): excess error by subject and by source of the question (original MMLU or new in MMLU-Pro).
All are reported whatever they show.

## Limits declared in advance
Stored responses of 2024 models, one per model; estimated cost; original MMLU questions may be in the models' training data; reference letters may be wrong. The verdict covers these questions and this mix of subjects.
Any outcome is reported as it comes, and nothing is changed after the opening.

## Commands
    python protocols/v3_decision/lock6/build6.py ZIPS POOLS --open
    PYTHONPATH=src python -m caac.pool_v1.crossmap POOLS --lock protocols/v3_decision/lock6/audit_lock_v3_lock6.json --out OUT --tier primary --claim relative
    python protocols/v3_decision/lock6/analyse6.py ZIPS POOLS/mmp_mmlupro analysis6.json
