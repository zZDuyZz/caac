# Grader audit, hand-read (7 Dec 2026)

Basis: the three-judge audit of answer equivalence on 3,431 unique non-trivial (gold, extracted answer) pairs of the Qwen3.5 pools
(Mistral-7B-Instruct-v0.3, Phi-3.5-mini-instruct, Granite-3.3-8b-instruct; majority vote), and the full-solution judge on 400 sampled
generations (Qwen3.5-2B/9B; GSM8K, MATH-500). Hand reading by the author with an LLM assistant (reading gold and answer strings; the generation
text of the 400 samples was not available for reading). All counts are of unique pairs, not of generations: how often each pair occurs in
the pools is not counted here.

## A. Math-Verify says equivalent, the judge majority says not (44 pairs)
- Judge wrong, answers equal (7): (0,9)u(9,36) = (0,36)\{9}; "-2,1" = "1, -2"; 1.2 = 6/5; 3.2 = 16/5; 998.5 = 1997/2; {1±sqrt5,-2} reordered;
  tan(1/2 arcsin 1/3), cot(...) = 3 -/+ 2 sqrt2 (checked by hand).
- Ordinal 12 vs 12^th (4 pairs): same answer in words; Math-Verify accepts.
- Gold bare number, answer with a unit or % (about 28 pairs: %, kg, cm, hours, degrees C, inch, m/s ...): value agrees; this is the leniency of Math-Verify
  (a unit or % written after the correct number is accepted). Counted as correct; it could be wrong only if a question asks for the unit-less value in another scale.
- Base subscript dropped (204_5 vs 204, 2516_8, 4343_6, 52_8; 4 pairs): accepted by Math-Verify; correct when the question fixes the base.
- Math-Verify wrong (1): gold 36, answer "36\dfrac{4}{11}?" (a mixed number, not 36).

## B. Math-Verify says not equivalent, the judge majority says equivalent (45 pairs)
- Math-Verify wrong, answers equal (12): (-inf,2)u(3,inf) vs {x | x<2 or x>3}; (0,9)u(9,36) vs "(0<x<9)u(9<x<36)" and vs "0<x<9 or 9<x<36";
  (3,4] vs "3<lambda<=4"; 4210_5 and 4343_6 with parentheses; -I vs the 2x2 matrix; matrix followed by "**"; row triple vs column vector (2);
  (1/49)(matrix) vs matrix of fractions; \text{(B)} vs "textbf{(B)}". All are formatting of the same answer.
- Judge wrong (33): different numbers or sets (e.g. [-sqrt3,sqrt3) vs (-sqrt3,sqrt3); 1/4 vs 0.5; 7/2 vs 1.75; 40 vs 0.40; 11,111,111,100 vs its neighbours).

## C. Full-solution judge on 400 samples (grader said wrong in all 47 disagreements; none the other way)
- 47 disagreements. By gold and extracted answer: 2 are grader errors (12 vs 12^th, 12^{\mathrm{th}} \text{ grade}); 1 is an extraction failure
  (extracted text "Step 2: Analyze Train 2", gold 145; cannot be settled without the solution text); 44 are judge errors (different numbers).
- The full-solution judge is therefore too lenient to serve as a reference for precision (it accepts different final answers), and is used
  only to bound the grader's false negatives: at most 3 of 400 (0.75%), about 0.5% by the clear cases.

## Reading for the paper
The grader's disagreements with LLM judges are mostly formatting of the same answer (sets, intervals, matrices, base subscripts), a few
dozen unique pairs among 3,431; the judges themselves are wrong more often than the grader. We state the grader as the label source and
list its known leniency (units, percent, base subscript) and strictness (formatting) in Limitations. No human grading is claimed.
