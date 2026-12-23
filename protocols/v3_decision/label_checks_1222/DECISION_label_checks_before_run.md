# Three checks on wrong labels, written before any of them ran (2026-12-22)

All are exploratory, change no lock and no audit code, and use the main cell (epsilon 0.02, s 0.20, delta 0.10, fixed-n).

## 1. A correction for NO-GO
The paper corrects a GO for a grader that flatters the policy. A grader can also work against it: it fails a right answer of the small model
(at most a share b of the right answers) or passes a wrong answer of the large one (at most a share a' of its wrong answers).
Then E[D_obs] <= Delta(1-b) + b(1-R_big) + a' R_big, so a NO-GO whose quality leg is tested at
eps'' = eps(1-b) + b(1-R_big) + a' R_big keeps its error level. The saving leg does not depend on grades.
Simulation: one policy that serves 80% of the questions, true Delta = 0.015 (the quality claim holds, so a rejection is wrong),
R_big in {0.05, 0.20}, (a', b) in {(0.05,0), (0.10,0), (0.20,0), (0,0.01), (0,0.02), (0.10,0.01)}, n in {1000, 3000}, 2,000 repetitions;
the audit's NO-GO quality leg at level delta/2 = 0.05, at eps and at eps''. Power at a true Delta of 0.08 with the same graders.
Prediction 1a: at eps'' the wrong-rejection rate is at most 0.05 in every cell. 1b: at eps it exceeds 0.05 in at least one cell.

## 2. How much leniency the 690 GO of the public map survive
As for the LLM-judged pools: for each GO, the quality test of the chosen policy is repeated at eps' = eps(1-a) - a R_big, a in {0.02, 0.05, 0.10},
c = 0, R_big from the grades. Prediction 2: more than half of the 690 pass at a = 0.05.

## 3. MMLU with corrected labels
MMLU-Redux 2.0 holds 5,700 MMLU questions (100 per subject) that people checked for errors. We match them to the MMLU part of RouterBench by question and
options, and audit the 55 pairs of the earlier RouterBench run (same lock and code) on the matched questions three times: with the source's grades;
without the questions that Redux flags (any type but "ok" and "expert"); and with the flagged questions dropped except those of type
"wrong_groundtruth" with one corrected letter, which are graded again by that letter.
A model's letter is read from its stored response; the parser must agree with the source's grade on at least 98% of the matched answers, or the third
run is not done for that model.
Prediction 3a: at least 90% of the pairs keep their verdict in the second run. 3b: no pair moves between GO and NO-GO in either run.

Seen before writing this: counts of the error types in MMLU-Redux, the first characters of the stored responses, and the published verdicts of the map and of
the RouterBench run on all 14,042 questions. No verdict on the matched questions.
Nothing is changed after the first run; all outcomes are reported.
