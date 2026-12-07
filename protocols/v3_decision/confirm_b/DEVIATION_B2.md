# Deviation B-2: engine context length for phi-4 on MATH-500

Date: 2026-12-06. Status: recorded before any Study B pool was audited.

## What the preregistration says
Max generated tokens per dataset: GSM8K 8192, MATH-500 16384, ARC-Challenge 2048.
The preregistration text does not state the engine parameter `max_model_len`.

## What happened
The run script passed `--max-model-len 18432` (16384 generated tokens plus prompt headroom)
for every model. For microsoft/phi-4, vLLM 0.32.0 refused to start: the model's
`max_position_embeddings` is 16384, so the engine cannot be configured above that.
(Phi-4-mini and the GSM8K / ARC runs were unaffected.)

## What was done
The phi-4 MATH-500 pool was generated with `--max-model-len 16384` and the preregistered
`--max-tokens 16384`. All other arguments are unchanged (8 samples, temperature 1.0,
top-p 1.0, greedy pass as in build_pool.py). The environment variable that lets vLLM exceed
the model's position limit was NOT set, because positions beyond 16384 are outside what
the model was trained for.

## Consequence
The prompt and the generation share the 16384-token window, so a long prompt reduces the
room for the answer slightly. Any sample that reaches the window is cut and has
`finish_reason=length`. A cut sample is graded like any other completion (it counts as correct
only if a final answer was already written before the cut), is left out of votes, and is counted by the truncation check (R5). The number of cut samples is
reported in the paper with the phi-4 MATH-500 result.

## Scope
Affects only phi-4 on MATH-500 (pool math500_qb). No preregistered threshold, policy,
prediction or the lock was changed. The pool records max_model_len in its metadata.

## Measured result (added 2026-12-07, after generation, before any audit)
Pool math500_qb: 4,000 samples (500 questions x 8) and 500 greedy completions.
No sample reached the window (`finish_reason=length` in 0 of 4,000; the longest sample used 8,291 generated tokens,
the longest prompt 778 tokens). One greedy completion (1 of 500) was cut. The window therefore did not bind in practice.

