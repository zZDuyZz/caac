# A1c MARC baseline: design, written BEFORE any MARC run (2026-12-21)

Question: on the SAME claim, candidate set, data and levels as the baselines B1-B7 and CAAC (relative claim, eps 0.02, s 0.20, delta 0.10), how often does MARC (arXiv 2611.20417, Sec. 4 and App. C) deploy a policy that in truth violates the claim (false GO), and how often one that meets it (power)?

## Adaptation (stated limits)
MARC is written for a contract (selective risk <= r*, coverage >= c*) with abstention. We apply its evidence rules unchanged in form to the CAAC claim by replacing the two contract margins:
- quality margin of policy pi: eps - mean(D), D in {-1,0,1} the paired error difference to the large model;
- saving margin: mean(d) / Bbar, d = (1-s) B - C, Bbar the study's mean large-model cost (= (mean(d) + mean cost)/(1-s), equal for all policies), so the unit is a fraction of the large model's cost (saving minus s).
Joint margin mhat(pi) = min of the two. This is our adaptation, not MARC as published; results say how MARC-style evidence behaves on this claim.

## Methods (alpha = 0.10 nominal, kappa = 0.25, B = 1000 bootstrap resamples of questions shared across policies, as MARC's displayed settings)
- MARC-S: T(b) = max_pi {mhat(pi) - mhat_b(pi)}, q = upper empirical (1-alpha) quantile of T; eligible = {pi : mhat(pi) - q >= delta}, delta = 0 (their frozen delta in {0, .02, .05}; .02 equals eps here so only 0 is meaningful).
- MARC-P: per policy one-sided bootstrap bounds U_R (upper, 1-alpha quantile of bootstrap mean(D)) and L_S (lower, alpha quantile of bootstrap saving margin); eligible = {pi : eps - U_R >= dR, L_S >= dS} with dR = dS in {0, 0.01}. Their published .05 exceeds eps = 0.02, which would forbid every GO, so it is not used.
- Selection (both): affordable set = eligible policies with mean cost <= (1+kappa) x the cheapest eligible; MARC-S picks the largest mhat - q, MARC-P the largest (eps - U_R) + L_S; ties by cost then index. Empty eligible set = defer (reported as not GO).

## Worlds and metrics
W1: the synthetic scenarios S1-S14 of bl_w1.py (same draws, seed tag "bl"), n in {150, 300, 600, 1200, 2400}, first 300 replicates per cell (MARC is run on 300, not 1000: 1000 bootstrap resamples per study). All other methods are re-scored on the same 300 for the comparison.
W2: plasmode on the 2,807 M4 configurations ONLY if the input pools are available; a random subset (seed fixed in the script) of configurations with and without a feasible policy, n in {250, 500}, 50 replicates. Not run otherwise.
Metrics: GO rate, false-GO rate (deployed policy violates eps or s in truth), power (deployed policy meets both), and for MARC the share of GO that replaced the cheapest apparent winner.

## Checks before reading results
X1: with the same bootstrap counts, the vectorised implementation equals a plain-Python loop on 30 random studies.
X2: simultaneous coverage of the MARC-S bound: in a fixed 8-policy world at n = 2400, P(all true margins >= mhat - q) over 300 replicates should be near 0.90 (asymptotic claim); we report the number found.

## Predictions (written before the run)
P1: MARC-S false-GO <= 0.10 in the multiplicity scenarios at large n and may exceed it at small n (asymptotic guarantee).
P2: MARC-P false-GO exceeds 0.10 in at least one of S12, S13 (no familywise correction).
P3: CAAC has the lowest worst-cell false-GO among CLT+Bonferroni, MARC-S, MARC-P; MARC-S has higher power than CAAC in most cells.
Whatever the outcome, it is reported.
