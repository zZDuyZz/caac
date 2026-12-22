# Lock 5: a voting cascade at the main tolerance, on outcomes not yet read

Written 2026-12-22, before any gold answer was matched to a response. The files in HASHES.txt are committed under the tag `lock5-freeze` and
pushed first; the build with `--open` runs only after the tag is public. One opening.

## Claim
Relative claim at the paper's main cell: eps 0.02, s 0.20, delta 0.10, fixed-n mode. Thresholds, tests, salt and code are those of
`audit_lock_v3.json`. The lock differs in the source, the pair and the policy grid.

## Data
RouterBench 0-shot, benchmark `grade-school-math`: 7,450 GSM8K-train questions, one stored answer per model. No generation is needed.
- Small system `cheap-duo`: draw 0 = gpt-3.5-turbo-1106, draw 1 = claude-instant-v1. Large model: gpt-4-1106-preview.
- Policies (4): gpt-3.5 alone (k=1); both, at vote share 0.5, 0.75 and 1. At 0.75 and 1 the pair serves when the two answers agree and escalates otherwise.
- Grade: the last number of the response equals the GSM8K reference (file `train.jsonl` of openai/grade-school-math, sha256 in HASHES.txt).
  Same rule for all three models. The source's own score is not used: it is a graded rating (0 to 1), not a 0/1 label.
- Cost: the source's estimated USD per response. Hard caps 0.01 USD (two cheap calls) and 0.03 USD (large call).

## What was known when this was written
- Response texts, costs, and quantities that need no gold answer: an answer is extracted from over 99.9% of responses, the two cheap models agree on 67.5% of the
  questions, and the agree-or-escalate policy costs about 52% less than gpt-4 alone. The pair was chosen on these numbers, so the saving leg is not blind.
- The mean of the source's own rating per model was printed once while checking the file (gpt-4 0.659, claude-instant 0.627, gpt-3.5 0.605). The joint behaviour
  that decides the quality leg (errors when the two cheap models agree, against gpt-4 on the same questions) was not computed.
- Pools of RouterBench's other benchmarks were audited earlier with other policies.

## Predictions
- P1: the verdict is GO. This is uncertain: simulated power is 0.7 to 0.95 if the policy errs 1 point more than gpt-4, and 0.2 to 0.4 at 1.5 points.
- P2: the verdict is not NO-GO.
- P3: if GO, the certified policy is the agreement policy (k=2, vote share 0.75 or 1), not gpt-3.5 alone.
- P4: if GO, S* is at least 0.45.
- P5: gpt-3.5 alone errs more than 2 points more than gpt-4.

## Limits declared in advance
Public responses of 2023 models, a benchmark that may be in their training data, and an estimated cost. A last-number rule makes some extraction errors; a sample of
disagreements between grade and text will be read afterwards and reported, without changing the verdict. Any outcome is reported as it comes, and nothing is changed after the opening.

## Commands
    python protocols/v3_decision/lock5/build5.py routerbench_0shot.pkl train.jsonl POOLS --open
    PYTHONPATH=src python -m caac.pool_v1.crossmap POOLS --lock protocols/v3_decision/lock5/audit_lock_v3_lock5.json --out OUT --tier primary --claim relative
