# Lock 7: one answer from a mixture-of-experts model, audited in measured GPU time

Written on 2026-12-23, before any generation on the 9,077 questions. The files in `HASHES.txt` are pushed before the GPU is
used and the script checks them. One opening. When this was written live run 2 was running and none of its results had been seen.

## Why
Live run 1 kept its quality and lost its saving once the cost was GPU time. This lock asks for GO in GPU time from the start, with
a pair of 2026, on questions outside mathematics, and with prices measured in the same run.

## Pair
Small: Qwen3.6-35B-A3B (3B parameters active per token). Large: Qwen3.6-27B (dense). Revisions are in `lock7.json`.
The pair was chosen in a pilot of three pairs by the rule written before that pilot (`../lock7_pilot/PILOT.md`; outputs in `../lock7_pilot/results/`).
The other two pairs did not qualify: at 2 points no policy of theirs reached an estimated chance of 0.90.

## Policy (one, so no correction for several)
The small model answers once, greedily, thinking off, at most 4,096 tokens. If the reply finished and holds a letter it is served. Otherwise the large model answers, with the same settings.
Prompt, grade and token cap are those of the pilot. The grade is an exact match of the last "answer is (X)" with the reference letter; a reply that was cut or has no letter is wrong.

## Questions
The 9,077 MMLU-Pro questions that the pilot left out (`../lock7_pilot/qids_confirm_9077.txt`; 13 subjects, no mathematics). Neither model has answered them for us. Lock 6 audited other models on them.

## Cost: GPU seconds
Each model answers all questions alone on one H200, in four blocks of about 2,270 questions in one fixed random order, after a warm-up on pilot questions.
Every block gives seconds per output token. **The registered prices are the least favourable ones: the slowest block of the small model and the fastest block of the large one.** They are treated as known.
The cost of a question under the policy is its small-model tokens at the first price plus, if it is escalated, its large-model tokens at the second. It is compared with the large model alone on the same question.

## Registered tests
Excess error at most 2 points, delta 0.10, the audit's fixed-n tests, in this order, the second only after GO on the first:

| | saving in GPU time at least |
|---|---|
| T1 | 10% |
| T2 | 20% |

## Expected
In the pilot (1,000 questions) the policy erred 0.8 points less than the large model (standard error 0.8), escalated 6.9% and saved 29% of the GPU time at a price ratio of 2.11.
Resampling the pilot to 9,077 questions gives GO on T1 and T2 in all of 20 runs at a ratio of 2.11 and of 1.9. At a ratio of 1.8 T2 passes in 3 of 20 and T1 in all.
Predictions, with intervals in `lock7.json`: T1 and T2 are GO; excess between -2.0 and 0.8 points; 5 to 9% escalated; price ratio 1.8 to 2.5; saving 20 to 38% of GPU time and 63 to 72% by parameters;
the certified ceiling for any router between 42 and 62% of GPU time.

## Declared now, reported whatever they show, and unable to change the verdict
- W, the worst case for cut replies. The large model loses a question when its reply is cut. W repeats T1 and T2 with every cut reply of the large model counted as right. (Pilot: 49 cut replies of the large model, excess 0.5 points in this case.)
- The excess error without the questions on which either model was cut.
- The certified saving; the same tests with mean prices, with parameters per token and with raw tokens; energy.
- The certified ceiling for every router (`src/caac/pool_v1/ceiling.py`), and the grading tolerance: the largest share of the small model's wrong answers that the grader may pass before GO fails.
- The small model alone, and the excess error by subject.

## What a GO here would mean, and its limits
The two models are about equally good, so a GO would say mostly that the small model is cheaper to run at this quality, less that the rule for escalation is clever. That is a finding about price, and it will be reported as one.
Answers are generated once per model and the policy is replayed on them; no traffic is served. The times hold for full offline batches with one model on the GPU. Keeping both models in memory costs memory that is not priced here.
One GPU type, one engine, one benchmark that both models may have seen in training.
Any outcome is reported as it comes. Nothing is changed after the opening.

## Commands
    bash protocols/v3_decision/lock7/run_lock7.sh
