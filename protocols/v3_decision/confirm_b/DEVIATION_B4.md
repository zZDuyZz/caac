# Deviation B-4: ARC-Challenge answers are graded by the preregistered "exact option letter"

Date: 2026-12-07. Status: recorded before any Study B pool was audited; no policy outcome has been computed.

## What the preregistration says
"Grader: Math-Verify (GSM8K, MATH-500); exact option letter (ARC-Challenge)". `build_b.py` labels the ARC pools `exact-letter`.

## What the generation script did
`build_pool.py` grades every dataset with the same path: last `\boxed{}` (else last number), then Math-Verify, with the legacy matcher as a fallback.
No ARC-specific letter grader exists in it. The one prompt (`prompts.py`) asks for the final answer in `\boxed{}`; the item lists its options as `A. text`.
Models answer in three forms: the bare letter (`\boxed{C}`), the letter with the option text (`\boxed{C. Planetary days will become shorter.}`),
or the option text alone. Only the bare letter matched the gold label, so the stored `correct` and `answer` fields undercount ARC badly
(greedy accuracy 0.511 for phi-4 and 0.458 for Phi-4-mini). The preregistered grader was therefore never applied to ARC.

## How it was found
While checking the six pools for completeness and truncation, before any audit: the ARC accuracies (0.51 and 0.46) were implausibly low for these models on a four-option
science benchmark, and the raw answers showed the pattern above. Only accuracies and answer formats were looked at; no policy, threshold or verdict.

## What was done
`regrade_arc.py` (sha256 in HASHES.txt) re-extracts each answer from the stored generation text and applies the preregistered rule: the answer is the option label.
Fixed rule: take the last `\boxed{}`; accept the label bare, in parentheses, followed by `. ) : -`, or followed by exactly the text of that same option;
otherwise accept the option whose text the answer equals exactly (fine key, then a coarse key; ambiguous or no match: no answer); a missing `\boxed{}` or any other string
gives no answer and is graded incorrect. If a label and an option text point to different options, the label wins. No special case for completions cut at the token cap.
Fields rewritten in the ARC pools only: `answer` (lower-case label), `answer_raw` (label), `correct`. All other fields, the generated text, the token data and the manifests are unchanged;
`meta.arc_regrade` records the rule. The original pools stay as generated. `answer` is rewritten too because the replay's vote classes are built from it.
The rule was written from the format of the stored text and refined once after a monotonicity check (completions graded correct before must stay correct; 3 of 10,548 for
Phi-4-mini do not, see below), not against any outcome. GSM8K and MATH-500 are not affected.

## Result of the regrade (10,548 completions per pool = 1,172 questions x 9)
| | phi-4 | Phi-4-mini |
|---|---|---|
| bare label | 5,795 (54.9%) | 5,002 (47.4%) |
| label + option text | 3,674 (34.8%) | 4,005 (38.0%) |
| option text only | 976 (9.3%) | 1,148 (10.9%) |
| no answer: unmatched / no `\boxed{}` | 103 (1.0%) / 0 | 271 (2.6%) / 122 (1.2%) |
| greedy / sample accuracy | 0.950 / 0.948 | 0.880 / 0.847 |
| label and text disagree | 0 | 6 (1 right if the label wins, 3 if the text wins) |
| right before, wrong now | 0 | 3 (no `\boxed{}`: 1; label with an unmatched text: 2) |

Sensitivity: reading every unmatched answer that starts with a valid label as that label would add 0 (phi-4) and 12 (Phi-4-mini) correct completions (0.1%).
Unmatched answers are graded incorrect, so the rule can only understate ARC accuracy; the share is reported in the paper.

## Consequence
Verdicts on the ARC pools use the regraded pools. No threshold, policy, grid, prediction or the lock was changed. The regrade is reproducible on CPU from the pools,
the text sidecars and the item file (`arc_items.json`, written by `load_arc_challenge`): `python regrade_arc.py POOL arc_items.json --out-dir DIR`.
