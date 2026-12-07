# Grader audit of the Qwen pools (Qwen3.5-2B, Qwen3.5-9B; GSM8K, MATH-500), hand-read, 7 Dec 2026

Raw pools (sha256 6d9f1fdf..., ad5a777b..., 2a19ef59..., 272a3bc2...), primary grading Math-Verify 0.9.0 as in the pools' meta.json.
Same procedure and scope as GRADER_AUDIT_STUDYB.md; pairs already read there were not read twice, new pairs were (about 400 + 45 near-numeric + 85 judged-correct-but-different-string).
Counts are generations (greedy + 16 samples for 2B, + 8 for 9B), as counted by `label_corrections.py` (which also catches the repeats of pairs already read in the Study B audit; the by-kind counts below are of the new pairs and are lower bounds). Generations with no extracted answer (cut or unparsed) are R5's concern:
2B GSM8K 1,125 of 22,423 (5.0%), 2B MATH-500 128 of 8,500, 9B GSM8K 12 of 11,871, 9B MATH-500 11 of 4,500.

| Pool | wrong -> actually right (grader too strict) | of generations |
|---|---|---|
| GSM8K  Qwen3.5-2B | 6 | 22,423 (0.03%) |
| GSM8K  Qwen3.5-9B | 9 | 11,871 (0.08%) |
| MATH-500 Qwen3.5-2B | 32 | 8,500 (0.38%) |
| MATH-500 Qwen3.5-9B | 10 | 4,500 (0.22%) |

Grader too strict, by kind: ordinal "12^th" for 12 (18 generations); sets and intervals written another way ("0 < x < 9 or 9 < x < 36", set-builder, "3 < lambda <= 4") (5);
the identity matrix written as -I or with trailing text (5); a row vector for a column vector, a scalar times a matrix (3); a base subscript in parentheses "(4210)_5" (2);
"2:00 PM" for gold 2 in GSM8K (4); tan/cot form of 3 -/+ 2 sqrt2 (1, partly cut in the print-out); 37.70 for 12 pi (1).
Grader too lenient: none with a wrong value found; accepted by design are a dropped base subscript (40_9 vs 40; 4 pairs), units and % after the right value.
Seen, not counted: unsimplified expressions equal in value to the gold (cot 10 (4 sin 10 - 1) for -sqrt3).
Not read: pairs of two different plain numbers that are not close to each other.

Reading: label errors of at most 0.4 points per pool, one direction (strict), ten times below eps = 0.02; Qwen pools were graded the same way as Study B's.
Limit: one reader, no second reader; the print-out cut some long answers (marked above).
