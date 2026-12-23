# M4 results (authors' run, verified in the container on 29/11/2026)

Two runs on the authors' machine (Windows 11, Python 3.14, 18 workers), same script (m4_run.py sha256 16ab75db...),
same 11 pools (data hashes in the headers, identical to the container copies):

| run | commit | lock (draft) | map | configs | C0 mismatches |
|---|---|---|---|---|---|
| earlier test (v3-8) | e22f672 | bd8a8e72... | map_rel38 (f3032a97...) | 2,807 | 0 |
| final tests (v3-11) | 1b55451 | 301cd7f1... | map_rel311 (8b70985c...) | 2,807 | 0 |

Verification: file hashes match `m4_files.sha256`; the code hashes in each header equal the source files of the
corresponding commit (16/16); 30 random (configuration, n_sub, rep) jobs per run, drawn with
`random.Random("C1-verify-20261129")` (20 uniform + 10 among GO / reachable sub-verdicts), re-run in the container
with `--verify` give identical sub and follow-up results (30/30 and 30/30; `verify_jobs_*.json`,
`m4_verify_container_*.json`). The partial and final run files differ only by the timing field `seconds`.

`m4_summary_*.json` = `m4_analyze.py` output (C0 mismatches 0). Readings fixed in DECISION_m4_before_run.md:
final tests, relative claim, all sizes: E1 reachable -> GO 0.656 (cluster CI 0.617-0.691; 0.631 at n=250,
0.716 at n=500) = "optimistic, report with a correction"; E2 unreachable -> full GO 0.009; E3 clear violation
1/4842, point violation 0.009; E4 NO-GO -> full GO 0/34860.
