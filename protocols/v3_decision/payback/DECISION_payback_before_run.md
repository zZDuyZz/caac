# U-b payback: how many deployed queries repay the audit? (written BEFORE any number is computed, 29/11/2026)

Scope: every configuration of the official relative map (map_rel311, sha256 8b70985c...) whose verdict is GO at the
registered cell (eps 0.02, s 0.20, delta 0.10). Reports are rebuilt with the committed code (a701139 = authors'
1b55451) and the official configuration (m4_run._build); a report is used only if its sha16 equals the map's
report_sha16 (otherwise counted as a mismatch and excluded, the count is reported).

Definitions (fixed now), per configuration, in the configuration's own cost measure:
- n = number of audited questions; B_i = big-only cost of question i; C_bar_B = mean B_i.
- Audit cost A = sum_i (max_pi small_part_pi,i + B_i): every candidate's small draws plus the big model's answer on
  every audited question (grading cost ignored; stated as a limitation).
- Certified saving per future query >= S* x C_bar_B (S* = certified saving of the report, same guarantee 1 - delta).
- Payback Q* = A / (S* x C_bar_B), and the ratio Q*/n.
Reported (whatever it shows): number of GO configurations, C0 mismatches, median and interquartile range of Q* and Q*/n
over all GO, by source and tier; the primary GO individually. No threshold, no selection; descriptive only.
Reading: Q*/n is the number of audit-sized batches of deployed queries needed to repay the audit with the certified
saving; small values mean the audit pays for itself quickly.
