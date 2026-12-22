# Deviation L6-1: which reference letter to use when the files disagree (22 December 2026)

The first `--open` run of build6.py (tag `lock6-freeze`, 09:17 local time) stopped at an assertion before any label was written: it required the four files to hold the same reference
letter for every question. No pool, audit or count of right answers was produced.

We then counted disagreements between the files' own `answer` fields, without comparing any of them with a response. On 6 of the 10,077 questions the oldest file (gpt-4o-mini, July 2024) holds
another letter than the three later files (gpt-4o and deepseek, September 2024; gemini flash, October 2024), which agree with each other on all questions. The benchmark's references appear to have been corrected in between.

Change: the reference is the letter on which the three later files agree, for all four models. One line of the builder differs (build6b.py). Lock, questions, grading rule, policies, costs,
predictions and secondary analyses are unchanged. The 6 questions can move an excess error by at most 0.06 points. The result without them is reported as well.

This file and build6b.py are pushed under the tag `lock6-freeze-2` before build6b.py runs with `--open`.
