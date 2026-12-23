# Live run 2: one answer from the small model, audited in measured GPU time

Written on 2026-12-23, before any generation of this run. It replaces the plan in `live1_load/`, which was never run; all
cells of that plan are kept here. The files in `HASHES.txt` are pushed before the GPU is used, and the script checks them.

## Why
Live run 1 passed at 2 points and saved 39.7% of the tokens weighted by parameters, but used 34% more GPU time than
phi-4 alone. Its policy asks the small model twice. Here the small model answers once and its own token probabilities
decide, and the cost that is audited is measured GPU time. The client program is not the cause of the lost time: from the
time stamps of live run 1 it added less than 0.1 ms per question at the median.

## The policy, fixed now (`one_answer`)
Phi-4-mini answers greedily, at most 1,024 tokens. The score is the sum of the log-probabilities of its output tokens. The
answer is served if it finished, holds an answer and scores above -32.0. Otherwise phi-4 answers (greedy, cap 8,192).
The score and the threshold were chosen on stored answers to 3,319 other questions (GSM8K test, 1,319, and the 2,000 of
Lock 4) among 6 scores and several thresholds. With this threshold the policy errs 1.3 and 1.1 points more than phi-4 on the
two sets (standard errors 0.5 and 0.3) and escalates 33% and 29%. Those errors helped to choose it, so they may flatter it.

## Questions
The 3,973 GSM8K-train questions of live run 1. Both models have answered them there, so they are not fresh. What is new:
the score was not stored in live run 1, the rule was chosen on other questions, and nobody has computed how this rule or the
small model alone does on these. No reference answer is read by the servers or the client.

## Design
Same GPU, model revisions, servers and prompts as live run 1, both models loaded. Five arms: `big_only`, `small_only` (greedy),
`one_answer`, `policy` (live run 1) and `policy_noseed` (the same without a seed for the sample). The last arm tests whether
per-request seeds slow the small model: vLLM's PyTorch sampler draws the noise of a seeded request separately.
Questions in flight: 16, 64 and 256, with the first 500, 2,000 and 3,973 questions in file order. Two repetitions of all 15
cells, the order of the arms reversed in the second. 200 questions per arm warm the servers and are not used.
**Gate.** On 200 Lock 4 questions the servers must give the stored serve-or-escalate decision on at least 90%.
Otherwise nothing else is sent.

## Registered tests
Only `one_answer` against `big_only` at 256 in flight, the load that keeps the GPU fullest.
Cost of a question: its output tokens times the seconds per token that `small_only` and `big_only` needed in the same
repetition; the policy's costs are then multiplied by one factor so that their sum equals the wall time the policy arm really took.
The audited saving is therefore a saving in measured wall time of the shared GPU. The unit prices are treated as known.
The audit's fixed-n tests at delta = 0.10, excess error at most 2 points, in this order, the second only after GO on the first:

| | saving in GPU time at least |
|---|---|
| T1 | 10% |
| T2 | 20% |

Each test is run on both repetitions and is GO only if both are GO, NO-GO only if both are NO-GO.

## Expected
By simulation from the 3,319 questions, if a phi-4 token costs at least 2.2 Phi-4-mini tokens in time, T1 and T2 are each GO
in about 90% of runs; at 1.8 only T1; at 1.5, the value of live run 1, neither. The ratio for a small model that only decodes
greedily at this load is not known. One request at a time it is near 3.
`predictions_live2.json`: excess between 0.3 and 2.0 points, 25 to 35% escalated, saving by parameters 36 to 46%. The verdicts
are not predicted.

## Reported whatever they show
All 30 cells: wall time, saving against `big_only`, energy, response times, token-time ratio. The tests with the cost of the
two other loads, marked as not registered. No cell is dropped; a cell cut by an interruption is run again from its start.
Live run 1 and its GPU time stay in the paper.

## Limits
One pair, one GPU, one benchmark whose training questions both models may have seen; questions already used once.
