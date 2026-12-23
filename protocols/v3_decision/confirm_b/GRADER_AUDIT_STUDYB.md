# Grader audit of Study B (Phi-4-mini-instruct, Phi-4; GSM8K, MATH-500), hand-read, 7 Dec 2026

Scope: every distinct (gold, extracted answer) pair of the four pools that the grader (Math-Verify, primary) judged WRONG and whose two
strings are not both plain numbers (764 pairs, all read), the 108 near-equal numeric pairs (ratio within 2% of 1, a sign flip, or a factor of 10, 100, 1000; all read),
and every pair judged CORRECT whose strings are not identical (about 610 pairs; those with a value, unit or format difference, 155, all read).
Pairs of two different plain numbers that are not near each other (about 2,130 pairs) were not read: they differ as numbers.
All counts below are numbers of generations (greedy + 8 samples per question; 11,871 per GSM8K pool, 4,500 per MATH-500 pool).
Not covered: generations with no extracted answer (cut or unparsed), which are R5's concern; ARC (exact letter, DEVIATION_B4).

| Pool | wrong -> actually right (grader too strict) | right -> actually wrong (grader too lenient) | net, points of accuracy |
|---|---|---|---|
| GSM8K  Phi-4-mini | 19 (0.16%) | 0 | +0.16 |
| GSM8K  Phi-4      |  9 (0.08%) | 1 (0.01%) | +0.07 |
| MATH-500 Phi-4-mini | 7 (0.16%) | 3 (0.07%) | +0.09 |
| MATH-500 Phi-4      | 8 (0.18%) | 0 | +0.18 |

Typical grader-too-strict cases: a unit or a currency word after the right number ("4 dollars", "100 roses") in GSM8K; "2:00 pm" for gold 2 (8 + 9 occurrences);
"12th grade" and "12^th" for gold 12 (MATH-500, 4 + 8); a decimal approximation of -sqrt(3) (-1.732); "6." for 6; one answer with trailing prose after the right value.
Typical grader-too-lenient cases: 0.0000668 accepted for 0.0000672 (relative tolerance); "1, 1" for 1; an answer that is a sentence ending in the right value (333);
"4 minutes and 18 seconds" for gold 4.
Accepted by design and counted as correct: a unit or % after the right value (about 10 pairs in GSM8K, 150+ in MATH-500), a dropped base subscript (52_8 vs 52).
Seen and not counted: eight generations whose final answer is an unsimplified expression equal in value to the gold (tan 100 + 4 sin 100 = -sqrt3); the grader marks them wrong.
Ambiguous scale, left as the grader had them (wrong): gold 70 vs answer 0.70 (7 generations).

Reading: the labels' errors are at most 0.2 points per pool and go in both directions, ten times below eps = 0.02. The counts are those produced by `label_corrections.py` (rules written from the pairs read).
Sensitivity of the verdicts to these corrections: see SENSITIVITY_LABELS.md (no verdict changes).
Limit: read by one reader (the author, with an LLM assistant), no second reader and no human-grader study.
