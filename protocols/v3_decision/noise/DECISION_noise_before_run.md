# P5c: grading errors and the verdict (written before the run)

Question. CAAC certifies a claim about the grades it is given. What happens to the verdict, read as a statement about the TRUE
correctness, when the grades contain errors? Nothing in the audit, the lock or the validator is changed.

## Design
Worlds as in tests/test_pool_v1_boundary.py: one policy, big-model error 0.2, coverage 0.8 (saving strong, so only the quality leg
decides), n = 1000, relative claim (eps 0.02, s 0.20, delta 0.10), fixed-n mode. The true excess error Delta of the policy is
0.025, 0.03 or 0.04, so the claim is FALSE in every world and any GO is wrong about the true claim. 300 repetitions per cell; the
world (true grades, costs) is the same in every setting of a cell, and only the grader's errors change.
Settings: S f (every grade of both models flipped with probability f; f = 0, 0.02, 0.05, 0.10, 0.20); Ls a (a wrong answer of
the SMALL model graded correct with probability a; a = 0.02, 0.05, 0.10, 0.20); Lb a (the same for the BIG model; a = 0.05, 0.20).
Escalated questions carry the big model's noisy grade (D = 0 on them, as the replay requires).
Tolerance for "within delta": wrong-GO rate <= 0.10 + 3 * sqrt(0.10 * 0.90 / 300) = 0.152.

## Declared expectations (reported as they come; nothing is edited after the run)
Symmetric noise shrinks the observed excess error to (1 - 2f) * Delta, so the audit is about a smaller quantity than the true one.
E1. f = 0: wrong GO <= 0.152 in all three worlds.
E2. f = 0.02 and 0.05: wrong GO <= 0.152 in all three worlds (observed Delta stays above eps).
E3. f = 0.10 at Delta = 0.025: observed Delta = 0.020 sits on the boundary, wrong GO <= 0.152; at Delta = 0.03 and 0.04 also <= 0.152.
E4. f = 0.20 at Delta = 0.025: observed Delta = 0.015, wrong GO > 0.152 (the guarantee for the true claim is lost); at Delta = 0.04
    (observed 0.024) wrong GO <= 0.152.
E5. Ls (lenient to the small model only): the grades make the small model look better by a * (its error rate), so wrong GO > 0.152
    at a >= 0.05 in the world Delta = 0.025, and the rate grows with a. This is a limitation to be reported, not a defect to be fixed.
E6. Lb (lenient to the big model): the policy looks worse, so wrong GO <= 0.152 in all worlds (conservative).
