# G1: what happens to the guarantee when questions are not independent — written BEFORE any run

Date: 2026-11-30. Nothing in the audit, the lock or the map is changed. Repository at c1977f7.
No clustered simulation and no subject-level number on real data has been computed when this file is hashed.
Known before: the subject label of every question of `lurume_mmlu_pro` (14 MMLU-Pro categories, matched by
question_id, 11,904 / 11,904; file `lurume_mmlu_pro_groups.json`), and the map verdicts of its 20 configurations
(7 GO, 7 INCONCLUSIVE, 6 NO-GO).

## Question
The audit's error bound assumes the audited questions are independent draws from the workload. Real benchmarks
come in clusters (subjects, sources, templates). How much does clustering inflate the rate of wrong GO, and is
the clustering in a real pool large enough to matter?

## Part A: clustered worlds (simulation, ground truth known)
Worlds: the 14 W1 scenarios S1-S14 (`baselines/bl_w1.py`, policies and cost laws unchanged), sizes
n in {150, 300, 600, 1200, 2400}.
Clustering: questions are grouped in consecutive clusters of size m (last cluster may be smaller), in generation
order; the audit order is the salted hash order as in W1, so clusters are not contiguous in the test order.
Every uniform draw of W1 (small cost, big cost, big-model error, and per policy the routing draw and the error
draw) is replaced by Phi(sqrt(rho) Z_{c,stream} + sqrt(1 - rho) e_i), with an independent cluster effect
Z_{c,stream} for each cluster and each stream, and e_i independent. Each stream keeps its exact uniform marginal
and streams stay independent of each other, so every policy's true error difference and saving, and therefore
the truth of the claim, are the same as in W1. Only the dependence inside a cluster changes.
Grid: rho in {0, 0.05, 0.1, 0.2} (latent intra-cluster correlation), m in {5, 20}; rho = 0 is run once per m.
Methods: the two adopted relative modes, F2 (fixed_n, default) and H1 (anytime), as `v311_methods.run_cands`
(reproduces the official audit, x0_repo.py). R = 1000 repetitions per cell, seed
int(sha256("g1|" + scenario + "|" + n + "|" + rho + "|" + m + "|" + rep)[:15], 16).
Reported per (rho, m, mode), whatever it shows:
- false GO: share of runs that say GO with a policy for which the claim is false, per scenario and n, and the
  maximum over cells; 95% Clopper-Pearson interval; compared with delta = 0.10.
- power: share of runs with a correct GO in scenarios where the claim is true.
- the achieved intra-cluster correlation of D (one-way ANOVA estimator, pooled over runs) for each cell, and the
  design effect 1 + (m - 1) ICC.
Predictions written now: (1) rho = 0 reproduces the W1 false-GO rates (max <= 0.10). (2) False GO rises with rho
and m. (3) At rho = 0.2, m = 20 the maximum false GO exceeds delta in near-boundary scenarios (S3, S12, S13).

## Part B: the real pool lurume_mmlu_pro (14 subjects)
Configurations: the 20 relative configurations of `lurume_mmlu_pro` in map_rel311, built with the official M4 code
path (m4_run._build), report by the official make_report (lock 301cd7f1..., code c1977f7 with floorfix; verdicts
are unchanged by floorfix).
B1 design effect: for each configuration and each candidate policy, the one-way ANOVA intra-subject correlation
of D_i (error difference) and of d_i (saving term), with the unequal-size m0; design effect 1 + (m0 - 1) ICC.
Reported: distribution over configurations of the largest design effect among the policies, and for the GO
configurations the design effect of the chosen policy.
B2 shift across subjects: for each GO configuration and its chosen policy, the point estimates of Delta and of the
saving on each subject alone, with their standard errors; reported: number of subjects on which the claim fails by
point estimate, and by more than 2 standard errors.
B3 cluster bootstrap: for each of the 20 configurations, B = 200 resamples of the 14 subjects with replacement
(all questions of a drawn subject, duplicated questions get suffixed ids), audited by the official report;
seed int(sha256("g1b|" + config + "|" + b)[:15], 16). Reported: share of GO / NO-GO / INCONCLUSIVE per
configuration, against the full-pool verdict. If B3 needs more than 30 minutes on 2 cores, it runs on the
authors' machine with the same script.
Prediction written now: subject clustering in MMLU-Pro is weak for D (design effect below 2 for most policies),
and the 7 GO keep GO in most resamples.
Nothing is tuned and nothing is selected. Rates are descriptive.
