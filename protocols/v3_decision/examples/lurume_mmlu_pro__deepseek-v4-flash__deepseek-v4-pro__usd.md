# CAAC report

**Verdict: GO**

Each verdict is wrong with probability <= 0.1: GO means the chosen policy's error rate exceeds the big model's alone (same questions, the big model's first answer) by at most 0.02 AND it saves >= 20% of the big-model-only cost, both tested on all questions at level delta/|Pi| (Bonferroni over the candidate set); NO-GO means every candidate policy fails one of the two claims. Assumes questions exchangeable with the deployment, costs bounded (structural range), candidates fixed in advance, and the declared use (fixed_n: the result is read once, at this n) fixed before the data were read.

- claim: relative, error within 0.02 of big-only (tests for declared use: fixed_n; fixed_n = read once at this n, anytime = valid at every look); big-only error 0.1313
- certified saving: at least 58% of the big-model-only cost with policy k1_tau1_cut257542_escalate (estimate 0.657173); wrong with probability <= 0.1
- questions: 11904 (all questions test every policy; design v3)
- candidate policies: 10; each leg at level 0.01; chosen (cheapest passing): k1_tau1_cut257542_escalate
- cost test: betting

## What to do

- Deploy policy k1_tau1_cut257542_escalate on questions like the audited ones.
- Budget with the certified saving (58% of the big-model-only cost), not with the point estimate.
- Re-audit on new data if the question mix or the models change.

## Risk and saving (all questions)

- served 11904, wrong 1576: risk 0.132392 (interval 0.124498 to 0.140583 at level 0.99)
- answered 1.0 of the tested questions; saving vs big model only: 0.657173

## Cost measures

- usd: GO (measured per generation (early-stopped draws estimated))
- verdict changes with the measure: no

## Break-even and certification cost

- break-even lambda: 0.971978 (configured lambda 1.0)
- lambda needed for the required saving: 1.2189
- questions needed (estimate): 0 (have 11904)

- even with zero harm (the policy never wrong where big-only is right), GO needs >= 228 questions with the exact harm-count test (more with the betting test) at level delta/10

## Data quality

- pool ok: True; levels: deepseek-v4-flash L1, deepseek-v4-pro L1
- cost bound / mean big-model cost: 164.705
- warning W_HEAVY_TAIL (deepseek-v4-flash): out_tokens p95/median = 9935/424 = 23.4 > 5.0: cost bounds are loose, an audit needs more questions
- warning W_HEAVY_TAIL (deepseek-v4-pro): out_tokens p95/median = 15505/589 = 26.3 > 5.0: cost bounds are loose, an audit needs more questions
- note: usd: cost of early-stopped draws is ESTIMATED in proportion to tokens used
- note: cost bound c_max is 165x the mean big-model cost: the cost leg has little power at this sample size (a lower cap, or a per-question bound, would help)
