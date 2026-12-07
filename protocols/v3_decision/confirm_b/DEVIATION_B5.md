# Deviation B-5: grader kind label in the ARC-Challenge pool metadata (7 Dec 2026)

First audit run of H1 (before any result was read): the two ARC-Challenge configurations returned NOT RUN. The pool validator
accepts grader.kind in (math-verify, exact, unit-tests, llm-judge, other) and `build_b.py` wrote "exact-letter" for ARC.
No correctness value of ARC had been read by any audit step; the validator stops before the replay.

Change: in `meta.json` of H1/phi_arc_challenge and H2/phi_arc_challenge only, grader = {kind: "exact", name: "exact-letter"}
(was kind "exact-letter"). The grading rule itself (exact option letter, DEVIATION_B4) and every row are unchanged.
H1 0bc26d9b91c06e2625c2b17aa6716b7c30bc6813534388b3f5c44831c1364edc -> 03e83a37778dbd3682962a6c8e128f50cf9959346bbc14b518a71f1fe8c23447
H2 d2fde20a4f589b649251871ec864b42d7ffe633ba6d3770369477f3993bc9e55 -> b57c0053e0ef82796e5b2ff96a14afb074b37fff9bceb562d3030bed8a0ac1fc
The whole H1 audit was then run again (all six configurations, same lock, same code). The first run's GSM8K and MATH-500 lines
are identical to the second. No lock, audit or replay code was changed. `build_b.py` (hashed) still writes "exact-letter"; the label is
patched after the build.
