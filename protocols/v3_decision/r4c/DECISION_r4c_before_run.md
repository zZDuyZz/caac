# Amendment v3-13 candidates: a calibrated evidence gap (R4) — written BEFORE any run

Date: 2026-11-30. User decision (30/11): fix R4 rather than only reword it. Known before: G6 (bootstrap worlds from
the first 300 configurations in the order sha256("g6|" + config_id)): extending a reachable INCONCLUSIVE pilot to
the stated size gave GO in 116/204 = 0.57, target 0.8; 0.92 when the true margin at that size is >= 3 SE, 0.39 at
[1, 3), 0.06 at (-1, 1). Wrong GO 0/272. The verdict tests are not touched: R4 is a planning output.

## Two causes, both in the current code (report._evidence_gap_relative + gap.gap_relative)
(1) Each leg is planned at power 0.8 and the total is the larger of the two sizes, so the joint power of the
two legs is below 0.8 when both bind. (2) The plan treats the pilot's empirical distribution as the truth and
takes the candidate with the smallest size, so the chosen candidate's effect is biased upward (selection).

## Candidates (fixed now; only R4 changes; the same min over candidates)
- V0: the current code (must reproduce the report's questions_needed exactly on every pilot; any mismatch stops).
- J: each leg planned at power sqrt(0.8) = 0.894 instead of 0.8.
- JS05: J, and before the bootstrap each leg's sample x (x = eps - D for quality, x = d for the cost leg) is
  shifted by -0.5 sd(x)/sqrt(n0) (n0 = pilot size, population sd); unreachable if the shifted mean is <= 0.
- JS10: as JS05 with a shift of -1.0 sd/sqrt(n0).

## Data (fixed now)
Bootstrap worlds as in G6 (DECISION_g6_before_run.md: draws with replacement from the full pool, truth known,
configuration built once by m4_run._build, official make_report for every audit), pilots n0 in {250, 500}, 5 per
size. Order of configurations: sha256("g6|" + config_id) over the 2,807 M4 configurations.
- DEV: positions 301-500 (200 configurations), pilot seed tag "r4d".
- CONFIRM: positions 501-800 (300 configurations), pilot seed tag "r4c".
Positions 1-300 (G6) are not used. For a pilot with reachable size Q_v under candidate v (Q_v <= 20,000), the
extension is the pilot plus Q_v - n0 fresh draws taken as a prefix of one extension stream per pilot (so the
candidates' extensions are nested); it is audited by the official report.

## Selection rule (DEV only) and adoption rule (CONFIRM only)
- On DEV, for each candidate: the share of reachable pilots whose extension reaches GO (pooled n0), the median Q,
  the share of pilots made unreachable, and wrong GO after extension. Choose the candidate with the smallest median
  Q among those with DEV share >= 0.80; if none reaches 0.80, the one with the highest share.
- On CONFIRM, only the chosen candidate and V0 are evaluated. Adopt the chosen candidate as amendment v3-13 if its
  CONFIRM share is >= 0.75 and its 95% Clopper-Pearson interval contains 0.80 or lies above it; otherwise keep V0
  and report both numbers. The result is reported either way.
- An adopted candidate changes only the R4 numbers (and the action line that quotes them) in reports; verdicts are
  unchanged. It is recorded as deviation 3-13 (made after the G6 result).
Predictions written now: J alone stays below 0.8; a shift is needed; the chosen candidate raises the median Q by
a factor between 1.3 and 3.
