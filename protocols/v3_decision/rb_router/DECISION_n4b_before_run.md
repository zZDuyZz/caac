# N4b: auditing a trained router (written before any router was trained)
Why: the N4a run on RouterBench had only "small model alone or a cost cut" as candidates, so 38 of 39 GO were price facts. LLMRouterBench is
already in the public map (31 pools). What is missing is an audit whose candidates come from a learned router. We train a deliberately simple
one ourselves; it is our router on RouterBench data, not a published router.
Data: RouterBench 0-shot, the five benchmarks with 0/1 scores for all 11 models (27,248 questions). Workloads: mixed (all five), mmlu, hellaswag.
Split: training half if sha256("caac-n4b-v1|"+sample_id) is even, else audit half. No audit-half outcome is read in training.
Router: per model, TF-IDF of the prompt (word 1-2 grams, min_df 3, 50,000 features, sublinear tf) and logistic regression (C=1) for P(correct).
Score of a pair = P(small correct) - P(large correct). Pi = 10 policies: serve the small model on the top 10%, ..., 90%, 100% of the scores;
the nine thresholds are quantiles of 5-fold out-of-fold scores on the training half. An unserved question goes to the large model only
(cost B, no small-model call). Router cost is not counted (a linear model on CPU).
Audit: audit3 of the official code, relative claim, eps=0.02, s=0.20, delta=0.10, fixed-n mode; cost bounds = largest observed cost (as in N4a).
All 55 pairs ordered by mean cost, 3 workloads: 165 configurations, all reported.
Reported: GO / INCONCLUSIVE / NO-GO, point-estimate GO, and for each GO whether the small model alone (100% policy) meets the quality margin at the
point estimate, whether it is GO by itself, and the share served by the chosen policy.
Predictions: P1 at least one GO on mixed whose chosen policy is not "small alone" while small alone is worse than the large model by more than eps.
P2 the point-estimate rule says GO more often than the audit. P3 most GO still have small alone within eps. P4 mixed has more GO of the P1 kind than mmlu and hellaswag together.
