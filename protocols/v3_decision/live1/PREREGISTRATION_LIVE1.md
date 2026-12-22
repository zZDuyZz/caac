# Live run 1: the policy certified by Lock 4, running as a system

Written on 2026-12-22, before any generation of this run. The files in `HASHES.txt` are committed under the tag
`live1-freeze` before the GPU is started; the run script refuses any other commit.

## Question
Lock 4 certified `k2_tau0.75_cut1024_escalate` for Phi-4-mini-instruct to phi-4 by replaying stored generations.
Does the same policy keep its quality and its saving when it runs live, deciding question by question, on questions
that neither the certificate nor its design has seen?

## Fixed in advance
- **Policy** (`live_policy.py`). Two calls to the small model at the same time: the greedy answer and one sample at
  T = 1, each stopped after 1,024 tokens. If both finish and give the same answer (Math-Verify equivalence, no
  reference), the greedy answer is served. Otherwise phi-4 answers (greedy, cap 8,192). Nothing is tuned here.
- **Questions**. All 3,973 GSM8K-train questions that are in neither the Lock 4 list (2,000) nor the A3 calibration
  list (1,500), order shuffled with seed 20261222: `qids_live1_gsm8k_train_3973.txt`.
- **Reference arm**. phi-4 alone (greedy, cap 8,192) answers the same questions in its own calls. An escalated question
  is therefore generated twice, once per arm; the two generations may differ, and the difference counts.
- **System**. Two vLLM 0.32.0 servers on one GPU, prompts, stop tokens and seeds as in Lock 4, prefix caching off, 64
  questions in flight. Four blocks of questions; within a block one arm runs after the other, the order alternating.
  Prompts are written without references, and the client never reads one.
- **Gate**. Before the first live question the servers answer 200 Lock 4 questions. The run goes on only if prompt
  lengths are identical, mean output tokens are within 10% of Lock 4, and the answers agree with the stored ones on at
  least 88% (small, greedy), 75% (small, sample) and 93% (phi-4) of the questions. If the gate fails, no live question is
  sent, the cause is fixed, and the change is recorded here as a deviation.

## Analysis (`analyze_live1.py`)
Excess error is the policy's errors minus phi-4's on the same questions, graded by Math-Verify 0.9.0. Cost is output
tokens weighted by parameters (lambda = 14.7/3.8), the measure of Lock 4. The tests are the audit's own fixed-n tests
for one policy at delta = 0.10. The cost range is widened, since an escalated answer is its own generation. Three
hypotheses are tested in this order, and a later one only if all earlier ones gave GO:

| | excess error at most | saving at least | why |
|---|---|---|---|
| H1 | 5 points | 20% | the claim Lock 4 certified |
| H2 | 2 points | 20% | the main tolerance of the paper |
| H3 | 2 points | 32% | the saving S* that Lock 4 certified |

Reported next to them, without a test: 90% bootstrap intervals, saving in raw tokens (lambda = 1), GPU time of the two
arms (wall time of complete blocks on the same GPU with both models loaded), response time under load and alone (100
Lock 4 questions, one at a time), escalations whose grade differs between the arms.

## Predictions
`predictions_live1.json`: excess error between -0.2 and +1.1 points, 85.5 to 88.4% served by the small model, saving 36 to
40% by parameters, H1 to H3 all GO. In raw tokens the policy writes more than phi-4 alone (about 90% more), as Lock 4
showed. GPU time was never measured, so no number is predicted.

## Rules
- Every result is reported as it comes, whatever the verdicts and the GPU time are.
- One run. After an interruption the same script continues with the unanswered questions; the wall time of an
  interrupted block is left out. No question, threshold or test changes after the first live answer.
- Known limits: benchmark questions sent by a client, not users; GSM8K-train may be in the training data of both models;
  one GPU, one load level.

## Dry run
`test_live1.sh` puts the stored Lock 4 generations behind two mock servers and lets the live system answer the 2,000
Lock 4 questions, with failed requests and a killed client on the way. The analysis returns the audited replay: 96 and 87
errors, 86.85% served by the small model, saving 38.26%.
