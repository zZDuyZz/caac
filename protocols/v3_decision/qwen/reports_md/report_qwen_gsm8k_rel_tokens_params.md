# CAAC report

**Verdict: NO-GO**

Each verdict is wrong with probability <= 0.1: GO means the chosen policy's error rate exceeds the big model's alone (same questions, the big model's first answer) by at most 0.02 AND it saves >= 20% of the big-model-only cost, both tested on all questions at level delta/|Pi| (Bonferroni over the candidate set); NO-GO means every candidate policy fails one of the two claims. Assumes questions exchangeable with the deployment, costs bounded (structural range), candidates fixed in advance, and the declared use (fixed_n: the result is read once, at this n) fixed before the data were read.

- claim: relative, error within 0.02 of big-only (tests for declared use: fixed_n; fixed_n = read once at this n, anytime = valid at every look); big-only error 0.0462472
- certified saving: none (no candidate policy passes the risk leg at this sample size)
- questions: 1319 (all questions test every policy; design v3)
- candidate policies: 50; each leg at level 0.002; chosen (cheapest passing): None
- cost test: betting

## What to do

- Keep the large model for this traffic: every candidate policy is rejected (7 on quality only, 39 on saving only, 4 on both).
- Trying other models or policies needs a new lock and new audit data.

## Cost measures

- tokens: NO-GO (measured tokens x configured prices)
- verdict changes with the measure: no

## Break-even and certification cost

- no policy passed both legs on all questions
- evidence gap (best-looking candidate (R_pi - R_big < eps and mean d > 0), each leg at power sqrt(0.8) on the pilot moved 1 standard error against the claim, tests at level delta/|Pi|): questions needed None (have 1319); no candidate has an observed error within eps of big-only and a positive mean of d: more questions of the same kind will not give GO
- with no disagreement between the two models (D = 0 on every question), the quality test of the fixed_n mode needs >= 349 questions for GO at level delta/50; with fewer, GO needs the small model to be right where the large one is wrong on enough questions

## Data quality

- pool ok: True; levels: Qwen3.5-2B L3, Qwen3.5-9B L3
- cost bound / mean big-model cost: 50.4209
- warning W_CORRECT_NO_KEY (Qwen3.5-2B): 184 generation(s) graded correct but without an answer_key (184 of them cut by the cap: a cut answer is not a vote by design)
- warning W_CORRECT_NO_KEY (Qwen3.5-9B): 4 generation(s) graded correct but without an answer_key (4 of them cut by the cap: a cut answer is not a vote by design)
- warning W_HEAVY_TAIL (Qwen3.5-2B): out_tokens p95/median = 8192/635 = 12.9 > 5.0: cost bounds are loose, an audit needs more questions
- warning W_META_SOURCE (*): source.url is empty: the report cannot say exactly where the data came from
- warning W_TRUNC (Qwen3.5-2B): 5.0% of generations cut by the cap (finish=length)
- note: cost bound c_max from the generation caps in meta.json
- note: cost bound c_max is 50x the mean big-model cost: the cost leg has little power at this sample size (a lower cap, or a per-question bound, would help)
