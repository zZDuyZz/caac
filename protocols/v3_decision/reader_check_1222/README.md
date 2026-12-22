# The authors' reading of 188 items (2026-12-22)

1. **What was run?** The authors read, with support from an LLM assistant, the 59 generations of the confirmation pool that
   an earlier LLM reading had flagged as graded too strictly, and the 129 items of the mathematics cascade (83 cheap answers
   that only the fairer grade accepts, 46 questions on which the cascade beats GPT-4).
2. **With what?** Each item showed the question, the benchmark answer and the end of the model's answer.
3. **What came out?** `verdicts.csv` (two first passes and the settled verdict), `agreement.json`, `lock5_settled.json`
   (the cascade recomputed with the settled verdicts).
4. **What does it change?** The grader is too strict on 58 generations, not 59. The mathematics cascade stays GO; its
   excess error is 1.4 points.
5. **Reproduce:** `python protocols/v3_decision/reader_check_1222/agreement.py`. `lock5_settled.json` needs the stored
   RouterBench generations, which are not redistributed here.

Limits: the excerpt of one flagged item (row 166) did not show the boxed answer, which is earlier in a very long generation.
The reading did not cover answers the assistant had not flagged, nor the 131 questions on which GPT-4 beats the cascade.
On 79 served questions both answers are graded wrong. In 68 they give the same value; if GPT-4 were right on the other 11, the test would
still pass (p = 0.020 at level 0.025). With the 3 ambiguous questions also against the cascade it would not (p = 0.026).
