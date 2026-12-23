# Load study after live run 1

Written on 2026-12-23, after live run 1 was read and before any generation of this study. It is exploratory. It has no
hypothesis test and gives no verdict. The verdicts and the GPU time of live run 1 stay as registered and reported.

## Why
In live run 1 the policy saved 39.7% of the output tokens weighted by parameters, but its blocks took 34% more GPU time
than phi-4 alone (287.2 s against 214.1 s, 64 questions in flight). A Phi-4-mini token was about 1.5 times cheaper than a
phi-4 token there, against 3.9 by parameters; the policy breaks even at about 2.1. Two explanations are measured here:
1. **Load.** With few requests in a batch the GPU is not filled, and a step of the small model costs almost as much as a
   step of the big one.
2. **Seeded sampling.** The PyTorch sampler of vLLM draws the noise of a request with its own seed separately, one
   request at a time, at every step. Only the small model samples, so only the policy pays for it. The seed served
   reproducibility; a deployed system does not need it.

## Design
Same GPU, servers, prompts, decision rule and token limits as live run 1 (`live_policy.py`), both models loaded.
- Arms: `big_only`; `policy` (seeded sample, as in live run 1); `policy_noseed` (the same without the seed field).
- Questions in flight: 16, 64, 256, with the first 500, 2,000 and 3,973 questions of the live run in file order.
- Two repetitions of all nine cells; the order of the arms is reversed in the second.
- Before the first cell, 200 questions per arm warm the servers and are not used.

## Reported, all nine cells, whatever they show
Wall time per question of each arm and the saving against `big_only` at the same load, for each repetition; energy from
`nvidia-smi` power readings; saving by parameters; share served by the small model; response time (mean, median, 95th
percentile); the ratio between the time of a phi-4 token and a Phi-4-mini token that the wall times imply. No cell is
dropped or repeated except a cell cut by an interruption, which is run again from its start. Answers are not graded:
quality was tested in live run 1.
