# MARC on configurations that are hard for asymptotic rules (written before the run, 2026-12-22)
Question: does the extra power of MARC-S over CAAC-Audit cost validity where costs are heavy-tailed or the best policy is near the border?
Configurations: the 42 of the 2,807 on which CLT with Bonferroni gave at least 5 wrong GO in 200 draws at n=250 or 500 in the FIRST baseline run
(baselines/results/bl_w2.jsonl.gz, seed tag "bl"). They are chosen as hard for a normal approximation, on draws not used here. No MARC result enters the choice.
Fresh draws (seed tag "MARC-risk"), n=250 and 500, 1,000 per cell, same draws for all rules: CLT+Bonf, MARC-S (buffer 0), the audit in both modes.
A cell fails if its wrong-GO rate is above 0.10 with exact binomial p<0.01; also with Bonferroni over the 84 cells (p<0.01/84).
Reported: failing cells, largest wrong-GO rate, power over cells with a feasible policy. Predictions: P1 the audit fails in no cell. P2 MARC-S fails in at least one.
The set is adversarial by construction: failure shares on it say nothing about a typical configuration.
