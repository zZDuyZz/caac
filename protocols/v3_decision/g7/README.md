# G7: M4 split by margin to the claim's boundary

Design: `DECISION_g7_before_run.md` (sha256 in `DECISION_g7_hash.txt`, hashed before any stratified number).
`python g7_margin.py REPO_ROOT POOLS_DIR MAP_JSONL g7_margins.jsonl [WORKERS]`, then `python g7_analyze.py` (see its
docstring). Code and result hashes: `code_hash_g7.txt`, `results_hash_g7.txt`. Inputs: M4 v3-11 runs, the 11 M4 pools
(sha256 equal to the M4 header), map_rel311 (sha256 8b70985c...).
