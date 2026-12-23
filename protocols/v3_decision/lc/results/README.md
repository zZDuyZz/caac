# Learning curve results (L1)

Design: `../DECISION_lc_before_run.md` (hashed before the run). Run on the authors' machine at commit 31efb31,
18 workers, 138.6 min; 2,807 configurations, C0 mismatches 0 (every full-pool run reproduced the map report byte for byte).

- `lc_header.json`, `lc_files.sha256`: as written by `lc_run.py`.
- `lc_runs.jsonl.gz`: gzip of `lc_runs.jsonl`; the uncompressed file has the sha256 in `lc_files.sha256`.
- `lc_summary.json`: `python ../lc_analyze.py lc_runs.jsonl ../../m4/results/m4_runs_v311.jsonl(.gz, uncompressed) lc_summary.json`.
- `lc_like_for_like.py` / `.json`: descriptive add-on, NOT in the design, written after the pooled numbers were seen:
  the n = 2000 row covers only the 209 configurations with >= 2000 questions (all have >= 3000), so every size is
  also reported on those 209 alone.
