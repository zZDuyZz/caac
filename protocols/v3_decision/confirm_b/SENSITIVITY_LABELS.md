# Sensitivity of the verdicts to label errors (7 Dec 2026)

Script: `label_corrections.py` (rules = the pairs read in GRADER_AUDIT_STUDYB.md / GRADER_AUDIT_QWEN.md). Same lock, same code, same pools otherwise.

## Study B, H1, relative claim (6 configurations)
Scenario "corrected": every generation read as wrongly graded is flipped (strict -> right, lenient -> wrong; 47 generations in all, counts by rule in corrections.json).
Result: all six verdicts unchanged (GSM8K lambda 1 NO-GO; the other five INCONCLUSIVE); the naive rule's choices unchanged (GSM8K and ARC, tokens_params, k2_tau0.75_cut1024_escalate);
certified savings S* unchanged (GSM8K -0.32, ARC -0.28); big-only error moves by at most 0.4 points (MATH-500 0.168 -> 0.164).
Scenario "ARC bound": every ARC generation with no letter extracted (and not cut) counts as correct (387 + 103 generations): an upper bound that no reading supports.
Result: all six verdicts unchanged; the naive rule no longer says GO on ARC (naive GO: 2 configurations -> 1). P2 (naive GO in more configurations than the audit) still holds (1 > 0).

## Qwen3.5-2B -> 9B (relative claim, the four configurations of the paper)
Baseline rebuilt from the raw pools reproduces the stored reports (report hashes identical).
Corrected labels (57 generations in all: 6 + 9 + 32 + 10): all four stay NO-GO; naive rule stays False on all; big-only error moves by at most 0.2 points (GSM8K 0.0462 -> 0.0455, MATH-500 0.030 -> 0.028).
