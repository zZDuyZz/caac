# xRouteBench as a third-party pool (exploratory, outside the lock and the map)

Design: `DECISION_xroute_before_run.md` (sha256 34420e52...), hashed before any audit; the question key was refined before any audit
(note in `DECISION_xroute_hash.txt`). Inputs (not redistributed; the card states no licence): `input_files_sha256.txt`.
`python xr_build.py IN_DIR POOLS_DIR REPO_ROOT` -> 12 pools, 7,767 questions, 18 models (`build_stats.json`);
`python xr_run.py REPO_ROOT POOLS_DIR LOCK OUT_DIR [WORKERS]` -> `map_xroute.jsonl` (3,622 configurations; the official report function, lock v3-13, relative claim);
`python xr_analyze.py map_xroute.jsonl aggregate.json`.

Result: GO 799, NO-GO 1,939, INCONCLUSIVE 884; point-estimate rule GO 1,254 (455 not certified); 108 GO with big-model error > 0.95.
Predictions P1-P3 held. The 3,622 report files (29 MB) are reproducible from the scripts and are not included.

| file | sha256 |
|---|---|
| map_xroute.jsonl | a2534b3099fc194aee7f8021417b86d1b21d2f24852f57b4f54371d20a8e689b |
| aggregate.json | b539d216ac7cc3162c61c3f6483da6278dc1d1fb0dfdb0d8f9c11bb6a478a667 |
| xr_build.py | 82202ba767b4b435d717e32e1954fec7167c848bdee74eb4324094b7c918eee8 |
| xr_run.py | 7c26f08df6f895de272ace61d60cb9e54930e0fc56dd6e9a978b0cd8be4438da |
| xr_analyze.py | 72c44a547168f79523eed4f4abe6343c7690491c08e556f3115ecf1d5c2da666 |
