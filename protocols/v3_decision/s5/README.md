# S5: the relative map regenerated with lock v3-13 (R4 calibrated)

Code: repository commit 25b77a5 (lock `audit_lock_v3.json`, status draft, hash 57cb9bb53e9d8147f5aaccb2bf834f46377cf91a83c79b7cf51148138c2716a2).
`python s5_map.py REPO_DIR POOLS_DIR LOCK_JSON OUT_DIR WORKERS OLD_MAP_JSONL` runs the official cross-source map in parallel parts and
compares every configuration with the previous map (map_rel311, sha256 8b70985c...).

Result: 6,031 configurations (39 pools); 0 not in the old map; **0 verdict differences**; 564 configurations changed in the R4 fields only
(planning output; verdicts, tests and lock unchanged).

| file | sha256 |
|---|---|
| map_rel313.jsonl | 933ee047e7ef6a1f1536a1eeab702edd3b6076a30822a4ae56150f11808c3330 |
| summary_rel313.json | cf24e2032dfb47adad4fd6624255e1e5d76f5e9606907738cd0cc960ada2e845 |
| s5_map.py | d0cc9f1377aa72a48e5f867e5471a48402d1a8552ae37d87a2e50fbaeb637017 |

The lock is a draft: results are not pre-registered. This map is the input of the M4 rerun (`../m4/`).

Rerun with lock v3-17 (2026-12-02): the map regenerated with the fixed `gap.betting_pass_rate` (38 pools, 28 carrying configurations) is byte-identical:
6,031 configurations, 0 verdict differences, 0 R4 differences, map.jsonl 933ee047...3330, summary.json cf24e203...e845. The fix changes no reported number.
