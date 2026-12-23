# After Lock 7: the escalated questions as their own batch

Written on 2026-12-23, while Lock 7 was running and before any of its results had been seen. It does not change Lock 7, whose verdict stands as registered.

## Why
Lock 7 prices every token of the large model at its speed in batches of all questions. Under the policy the large model answers only the escalated
questions, and these are the hard ones: in the pilot 6.9% of the questions carried 20% of the large model's tokens, and half of them reached the cap.
Run as their own batch they may cost more per token. In the pilot a price 1.5 times as high would cut the saving in GPU time from 29% to 19%.
Live run 2 showed that the speed of a model depends on how its work arrives, so this price is measured, not assumed.

## Design
The escalated questions are those whose small-model reply in Lock 7 was cut or had no letter; no reference answer is read to find them.
The large model answers exactly these, as one batch, with Lock 7's engine, model revision and settings, after the same warm-up, twice.
Price of an escalated token: the slower of the two repetitions. Prices of the small model and of the large model alone: those registered in Lock 7.
T1 (10%) and T2 (20%) of Lock 7 are recomputed with these prices on Lock 7's grades. Reported whatever they show, beside Lock 7's verdict.

## Limits
Offline batches with one model on the GPU at a time; nobody gets an escalated answer before the small model has answered all questions.
