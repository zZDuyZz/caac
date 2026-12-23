# M4 rerun with the calibrated R4 (amendment v3-13) — written BEFORE the run

Date: 2026-12-01. Nothing below has been run on the full set when this file is hashed.
The design of `DECISION_m4_before_run.md` (hash d6b1eff6...) applies unchanged: same configurations rule, sizes,
R = 10, seeds, follow-ups, E1–E4, readings and limits. Only the code and the map differ.

## What changes

- Code: repository at commit 25b77a5 (lock v3-13, draft, hash 57cb9bb5...). The report's evidence gap (R4) now plans each
  leg at power sqrt(0.8) on the pilot shifted one standard error against the claim; verdicts, tests and lock are unchanged.
- Map: the regenerated relative map (`map_rel313.jsonl`, sha256 933EE047E7EF6A1F1536A1EEAB702EDD3B6076A30822A4AE56150F11808C3330;
  6,031 configurations, 0 verdict differences from the earlier map, 564 R4 changes). M4 uses its 2,807 configurations
  on the same 11 pools (pool hashes in the header are compared with the earlier header).
- Harness: `m4_run.py` and `m4_analyze.py` are the files of the earlier M4, byte for byte. Output goes to a new directory.

## Checks that must pass before a result is used

- C0 as before (the harness on all questions reproduces the map report byte for byte); any mismatch stops the analysis.
- C1 (new): the subsample verdicts and the GO/NO-GO follow-ups do not depend on R4, so E3 and E4 must equal the earlier
  run exactly (E3 clear violations 1 of 4,842; E3 point violations 43 of 4,842; E4 0 of 34,860; verdict transitions of
  GO and NO-GO unchanged). Any difference stops the analysis and is reported.
- C2: after the run a check re-runs 30 random jobs with `--verify` and requires identical report hashes.

## What is reported (whatever it shows)

- E1 reachable calibration under the new R4, by n_sub and overall, with the cluster bootstrap interval, beside the earlier
  66% (62–69%) at target 0.8; the share of reachable statements that cannot be checked (Q larger than the pool), which is
  expected to fall because the new plans are smaller.
- E2 unreachable: the share with a full-pool GO, under the new partition of reachable/unreachable.
- Prediction written now: E1 rises above the earlier 0.656 because the plan is now calibrated on bootstrap worlds
  (0.93 on confirmation); it may still stay below 0.8 near the boundary (Appendix on M4 failures: 12% within one standard error).
  We do not predict that it reaches 0.8.
- Reading fixed now (same as before): >= 0.7 "usable as written"; 0.5–0.7 "optimistic, report with a correction";
  < 0.5 "not usable as a planning number" (the report wording would change, as a deviation with the authors' approval).
  The adoption of v3-13 stands on the confirmation run; this rerun is a check on real follow-up and cannot undo it,
  but its number is what the paper states.

## Disclosure

A timing smoke of the harness (first 127 configurations by sorted id, 2 workers, about 10 minutes) was run for speed only
before this file was hashed; its tables were not read and it was killed.
The harness is not resumable: it writes `m4_runs.jsonl` once at the end (`m4_runs.partial.jsonl` is for diagnosis).
