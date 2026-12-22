# Reading of the grader's output on the Lock 4 pool (2026-12-22)
Read by an LLM assistant. The authors later read the 59 generations flagged as graded too strictly and confirmed 58
(`../reader_check_1222`); `lock4_labels_summary.json` counts 45 small and 13 large. `flags.json`: A = right value graded wrong (46 small, 13 large), B = right parts without
the requested total (15, 22). `goldsuspect.json`: 22 questions on which both models settle on one answer that is not the reference.
`qs.json`, `qb.json`: every pair that was read. `lock4_labels_summary.json`: verdicts after correction.
