# Deviation B-1: parameter counts and primary pairs for the study B model pair

The lock's `pairs.nominal_params_b` has no entry for the Phi models and `pairs.primary` lists only existing sources, so the official path finds no primary pair and no `tokens_params` cost.
Study B therefore uses `audit_lock_v3_studyB.json`: a copy of `protocols/audit_lock_v3.json` (draft, hash 57cb9bb5...) in which only
`pairs.primary` gains the drawn pair under source `phi` (pool names `phi_<bench>`) and ``cost.measures` gains the source with the qwen rule (`tokens_params`, `tokens_lambda1`) and `pairs.nominal_params_b` gains Phi-4-mini-instruct 3.8, Phi-4 14.7 (Hugging Face Hub parameter counts, billions)
and `note` mentions this file. Every other key is identical (checked by `diff_lock.py`). Policies, thresholds, salt, grids: unchanged.
The sha256 of the copy is in HASHES.txt and is quoted in the results; the main lock file is not modified.
