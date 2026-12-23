# Blind check of the grader for R1

`sample_items.json`: the 404 items shown to the graders (question, reference, the small model's served answer), in the shown order.
`sample_key.json`: how they were drawn (seed 20261223) from the answers that R1's certified policy (k2_tau0.75_cut512_escalate)
serves from the small model in `ver/l4re_full/phi_gsm8k`: 350 of the 1,653 that Math-Verify passed and all 54 that it failed,
with each item's grader label. The graders did not see this file.
`grades_all.csv`: the grading of all 404 items; `grades_second.csv`: a second, independent grading of a random 50.
`check.py` recomputes the numbers of Appendix F.2.
