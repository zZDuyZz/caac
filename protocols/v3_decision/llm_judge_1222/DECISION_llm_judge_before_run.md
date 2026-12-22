# Audit of the LLM-judged pools of LLMRouterBench, written before any audit of them (2026-12-22)

Why: a reader asked for tasks whose answers are free text and are graded by an LLM judge. Lock v3 leaves these pools out of the map
and allows "an exploratory run" with `--tier excluded`. This is that run. It is exploratory and not pre-registered.

Pools: simpleqa/test (4,326 questions, 13 models), hle/test (2,157, 14 models), arenahard (749, 33 models). The subsets of these
pools (simpleqa/subset_500, hle/subset_500, arenahard_coding, _creative_writing, _math) are not run because they overlap with them;
arenahard/test has one model.
Claim, tests, policies, salt and code: lock v3 (relative, epsilon 0.02, s 0.20, delta 0.10, fixed-n), `caac.pool_v1.crossmap --tier excluded`.
Grades: the source's LLM judge, taken as given. We do not check the judge.

Second step, for each GO: the quality test is repeated for the chosen policy at the smaller tolerance of the grading-error appendix,
eps' = eps(1-a) - a*R_big, for a = 0.02, 0.05 and 0.10 (a: share of wrong small-model answers that the judge passes; strictness to the
large model c = 0; R_big = observed error of the large model). eps' may be negative: the policy must then be better than the large model.

What was seen before writing this: the accuracy and mean cost of every model on simpleqa/test and hle/test (a listing made to check
that the pools are usable). No verdict, no paired difference and nothing on arenahard.

Predictions
P1 At least one GO on simpleqa/test.
P2 The point-estimate rule says GO in more configurations than the audit.
P3 In more than 80% of the GO the cheaper model alone has the lower error (a price fact, as on the map).
P4 At a = 0.05 more than half of the GO pass the quality test at eps'.
Nothing is changed after the first run; all outcomes are reported.
