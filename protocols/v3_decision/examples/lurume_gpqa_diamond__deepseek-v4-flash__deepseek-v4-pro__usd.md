# CAAC report

**Verdict: INCONCLUSIVE**

Each verdict is wrong with probability <= 0.1: GO means the chosen policy's error rate exceeds the big model's alone (same questions, the big model's first answer) by at most 0.02 AND it saves >= 20% of the big-model-only cost, both tested on all questions at level delta/|Pi| (Bonferroni over the candidate set); NO-GO means every candidate policy fails one of the two claims. Assumes questions exchangeable with the deployment, costs bounded (structural range), candidates fixed in advance, and the declared use (fixed_n: the result is read once, at this n) fixed before the data were read.

- claim: relative, error within 0.02 of big-only (tests for declared use: fixed_n; fixed_n = read once at this n, anytime = valid at every look); big-only error 0.0903614
- certified saving: none (no candidate policy passes the risk leg at this sample size)
- questions: 166 (all questions test every policy; design v3)
- candidate policies: 10; each leg at level 0.01; chosen (cheapest passing): None
- cost test: betting

## What to do

- Not decided yet. About 544 more questions of the same kind (710 in total) would likely give GO with k1_tau1_cut32768_escalate (planning estimate, power 0.8); the risk leg needs them.
- Collect them, then run the whole audit once on all questions under the same lock.
- This pool has 166 questions, below the minimum 228 at which even perfect data could give GO.

## Cost measures

- usd: INCONCLUSIVE (measured per generation (early-stopped draws estimated))
- verdict changes with the measure: no

## Break-even and certification cost

- no policy passed both legs on all questions
- evidence gap (best-looking candidate (R_pi - R_big < eps and mean d > 0), power 0.8, tests at level delta/|Pi|): questions needed 710 (have 166); blocking leg: risk
- even with zero harm (the policy never wrong where big-only is right), GO needs >= 228 questions with the exact harm-count test (more with the betting test) at level delta/10

## Data quality

- pool ok: True; levels: deepseek-v4-flash L1, deepseek-v4-pro L1
- cost bound / mean big-model cost: 34.0683
- warning W_HEAVY_TAIL (deepseek-v4-flash): out_tokens p95/median = 49890/2453 = 20.3 > 5.0: cost bounds are loose, an audit needs more questions
- warning W_HEAVY_TAIL (deepseek-v4-pro): out_tokens p95/median = 60597/6654 = 9.1 > 5.0: cost bounds are loose, an audit needs more questions
- note: usd: cost of early-stopped draws is ESTIMATED in proportion to tokens used
- note: cost bound c_max is 34x the mean big-model cost: the cost leg has little power at this sample size (a lower cap, or a per-question bound, would help)
