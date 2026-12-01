# G2-G5: worst case, tightness, size of the candidate set, and a negative control — written BEFORE any run

Date: 2026-11-30. Nothing in the audit, the lock or the map is changed. Methods: the two adopted relative modes F2
(fixed_n) and H1 (anytime) as `v311_methods.run_cands` (reproduces the official audit, x0_repo.py). Worlds use the
W1 arithmetic (`bl_w1.draw`; a policy is (c, q, a, b): the small model answers a share q, its error difference is
Delta = q (b - a), its saving is q - c E[A]/E[B]). eps = 0.02, s = 0.20, delta = 0.10. A GO is wrong when the
chosen policy does not meet the claim in truth. All rates come with Clopper-Pearson 95% intervals.
Known before: W1 (14 scenarios) under F2 and H1: max wrong GO 0.019 (F2) and 0.006 (H1) at 1000 repetitions (G1,
kappa = 0); X7 (single leg at the null boundary): worst size/alpha 0.838.

## G3 tightness at the boundary
One policy (|Pi| = 1). (i) quality boundary: c = 1, q = 0.7, a = 0.03, b = 0.03 + eps (1 + 1e-6) / q (claim false
by a hair, saving 0.37, far above s); (ii) saving boundary: a = b = 0.03 (Delta = 0), q such that the saving is
s - 1e-6. Uniform costs. n in {150, 300, 600, 1200, 2400}; R = 20,000 repetitions per cell, seed tag "g3".
Reported: wrong-GO rate / delta per cell and mode. Prediction: at most 1 (plus noise) everywhere; between 0.3
and 1 for the quality boundary at the larger n.

## G4 size of the candidate set
|Pi| in {1, 5, 10, 30, 100}. (i) all policies at the quality boundary of G3(i), independent routing and error draws
(the W1 model shares only the costs and the big model's errors); (ii) the same policy repeated |Pi| times
(identical draws, perfectly correlated); (iii) power: one feasible policy (c = 1, q = 0.7, a = 0.03,
b = 0.03 + 0.01/q) plus |Pi| - 1 copies of the boundary policy (i). n in {300, 1200}; R = 5,000, seed tag "g4".
Reported: wrong GO per cell for (i) and (ii); correct GO for (iii). Prediction: wrong GO stays <= delta and falls
as |Pi| grows (union bound), most in (ii); power in (iii) falls with |Pi|.

## G2 worst case search
Single-policy and two-policy worlds just outside the claim. Grid: q in {0.3, 0.5, 0.7, 0.9}; a in {0, 0.015, 0.03};
Delta = eps x f with f in {1.01, 1.1, 1.25}; costs uniform or lognorm; c chosen so the saving is s + 0.1 (quality
boundary); plus the saving-boundary family a = b = 0.03 with saving s x (1 - g), g in {0.01, 0.05}. n in {150, 600,
2400}. Stage 1: R = 2,000 per cell (seed tag "g2a"). Stage 2: the 5 cells with the highest stage-1 rate are rerun
with R = 20,000 fresh repetitions (seed tag "g2b"); only stage 2 is used as the estimate of the worst case (stage 1
selects, so it is biased upward). Prediction: the stage-2 worst case is <= delta.

## G5 negative control: choosing after seeing the data
W1 worlds S1-S14, n in {150, 300, 600, 1200, 2400}, R = 1000 (seed tag "g5"). Compared, on the same draws:
(a) F2 as declared; (b) mode shopping: GO if F2 or H1 says GO; (c) selection without correction: the policy with
the best point estimate on the data (largest min of the two standardized legs) is audited alone (|Pi| = 1, full
delta); (d) peeking: F2 run on the first half, the second half and all questions; GO if any says GO.
Reported: max and pooled wrong GO for each. Prediction: (a) <= delta; (b) and (d) inflate it moderately; (c)
exceeds delta in the near-miss grids S12 and S14.
Nothing is tuned and nothing is selected beyond the stage-1 selection of G2, which is declared above.
