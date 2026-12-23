# Live run 3: the policy of live run 2, one model after the other

Written on 2026-12-23, after live run 2 had been seen and before any generation of this run. It is a follow-up to explain that result,
not a new registered claim about the policy, and it will be reported as such.

## Why
Live run 2 is NO-GO in GPU time: the policy used 19% and 10% more than phi-4 alone. At the prices of each model running alone in the same
repetition the same tokens would have cost 32% less. The logs of the two servers show where the time went: while both models were at work each one
ran at less than half of its own speed at a similar number of running requests. The two models share one GPU, and phi-4 works on small batches of escalated questions.
If that is the reason, the saving should come back when the models take turns: Phi-4-mini answers all questions, and then phi-4 answers the escalated ones as one batch.

## Design
Everything is as in live run 2 (policy, threshold -32.0, 3,973 questions, revisions, servers, 256 in flight) except the order of the work.
Arms: `staged` and `big_only`, three repetitions, the order of the arms alternates. The time of `staged` runs from its first request to its last, both passes and the gap between them included.
Both models stay loaded; an idle server uses memory but no compute.

## Fixed now
- Main number: the saving in GPU time of `staged` against `big_only`, in each repetition. Prediction: between 20 and 35% in all three.
- The audit's tests of live run 2 (T1: 10%, T2: 20%; excess at most 2 points; delta 0.10) are computed for each repetition with the measured prices of each pass.
  The quality test had p = 0.07 and 0.12 in the two repetitions of live run 2, so with these 3,973 questions a GO is about as likely as not, whatever the saving. No verdict is predicted.
- All three repetitions are reported, whatever they show. The NO-GO of live run 2 stands.

## Limits
This is a way to work through a batch, not to answer users as they come: nobody gets an escalated answer before the first pass is over.
The questions have now been used three times.
