# B4 strata: declared before any count by stratum (30/11/2026)
Input: map_rel311.jsonl (sha256 8b70985c47391735902b74070270894f8d69638d90293d176984a6f2d7ab94c4), M4 runs m4_runs.jsonl (v311). Nothing is re-run; this only groups existing verdicts. Exploratory: no claim in the paper rests on it.

1. Family (file family_table.json, hashed with this file). Primary rule = lineage (column 1); sensitivity = vendor (column 2). A pair is "same family" if small and big share the family under the rule. Sources for lineage: HF base_model tags, model cards, papers (column 3).
2. Difficulty of a configuration = big_only_error in the map (error of the larger model alone on the pair's questions). Strata fixed in advance: easy < 0.10; medium 0.10-0.30; hard >= 0.30. No other cut points will be tried.
3. Reported per stratum (family x difficulty, and each margin): configurations, pairs, GO / NO-GO / INCONCLUSIVE counts; tier (primary/secondary). For configurations in M4: at n_sub=500, share of GO among full-GO configs (pooled over reps) and counts of wrong-direction flips (sub GO & full NO-GO; sub NO-GO & full GO).
4. Wording in the paper: descriptive counts; no test across strata; differences are not attributed to family or difficulty causally (pairs share models and benchmarks).
