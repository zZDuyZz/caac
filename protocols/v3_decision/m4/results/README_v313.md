# M4 rerun with R4 v3-13 (run on the authors' machine, checked in the container on 01/12/2026)

Same script (`m4_run.py` sha256 16ab75db...), same analysis (`m4_analyze.py` 8d61bee6...), same 11 pools (data hashes in the header), new map
`map_rel313` (933ee047..., `../../s5/`). Header: commit 25b77a5, `dirty_src_or_protocols` false, lock 57cb9bb5..., 2,807 configurations,
n_sub 250 and 500, 10 reps, 18 workers, Windows 11, Python 3.14.0. Design and readings: `../DECISION_m4_rerun_before_run.md` (hash in `DECISION_m4_rerun_hash.txt`).

Checks: C0 0 mismatches (the run on all questions reproduces the map's report byte for byte). C1: E3 and E4 equal the earlier run exactly
(clear violation 1/4,842; point violation 43/4,842; E4 0/34,860). C2: 30 jobs drawn with `random.Random(313)` re-run in the container with `--verify`
are identical (`verify_jobs_v313.json`, `m4_verify_container_v313.json`). The code hashes of the header equal the source files of 25b77a5 (16/16).

Result (all sizes): E1 reachable -> GO 250/278 = 0.899 (cluster CI 0.844-0.941; 182/204 at n=250, 68/74 at n=500); uncheckable share 2,880/3,158 = 0.912;
E2 unreachable -> full GO 625/13,280 = 0.047. Reading fixed beforehand: >= 0.7 usable. Prediction "higher than 0.656" held.
`../../g7/g7_summary_v313.json` re-splits these runs by margin with the unchanged G7 script (margins depend on the pools, not on R4).
`m4_runs_v313.jsonl.gz` is `m4_runs.jsonl` gzipped (mtime 0): sha256 of the uncompressed file 269de5cf1fb79a7ef19f2f4819f4f4741bbc9525672945372678db349907a54c.
