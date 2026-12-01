# The Qwen3.5-2B -> 9B audit (S7): our test split, opened once

**Draft lock, hash 57cb9bb53e9d8147f5aaccb2bf834f46377cf91a83c79b7cf51148138c2716a2, not pre-registered** (deviation 3-15).
Design, readings and predictions: `DECISION_qwen_before_run.md` (rev.1, sha256 b11c39a8...; rev.0 kept as `DECISION_qwen_rev0_superseded.md`,
changed only P5), written and hashed before any pool was built or audited. The split was opened once; nothing was re-run after the results.

## Result (relative claim, eps 0.02, s 0.20, delta 0.10, fixed_n; absolute alpha 0.10)
| pool | measure | relative | absolute | legacy rel. | legacy abs. |
|---|---|---|---|---|---|
| MATH-500 | tokens_params (lambda 4.5) | NO-GO | INCONCLUSIVE (unreachable) | INCONCLUSIVE (unreachable) | NO-GO |
| MATH-500 | tokens_lambda1 | NO-GO | NO-GO | NO-GO | NO-GO |
| GSM8K | tokens_params (lambda 4.5) | NO-GO | INCONCLUSIVE (unreachable) | NO-GO | NO-GO |
| GSM8K | tokens_lambda1 | NO-GO | NO-GO | NO-GO | NO-GO |

Predictions: P1, P2, P3 held; **P4 failed** (it said at least one pool is GO or reachable INCONCLUSIVE with tokens_params; relative is NO-GO on both).
C5 rule (`../c5/`): all four relative configurations are NO-GO, so m_c = 0 and m_b = 0 for both benchmarks: no GPU is rented, X1 is not run.
X3 (legacy grade) is `out_legacy_*`; X4 (token tails) is `x4_summary.json`.

## Files
- `qwen_build.py`: Day-2a PoolRecord files -> CAAC-Pool v1 (`pools/primary`, `pools/legacy`); source files in `pool_files_sha256.txt`.
- `run_header.json`: sha256 of the 16 `pool_v1` code files and of the decision file at run time.
- `out_rel`, `out_abs`, `out_legacy_rel`, `out_legacy_abs`: `map.jsonl`, `summary.json`, `reports/` (all reports and the sensitivity cells).
- `qwen_x4.py` -> `x4_summary.json`; `qwen_frontier.py` -> `frontier_rel.json`; `qwen_table.py` writes the paper tables.
- `reports_md/`: Markdown of the two relative `tokens_params` reports (`caac.pool_v1.report.to_markdown`).

## Reproduce (CPU, minutes)
```
python -m caac.pool_v1.crossmap protocols/v3_decision/qwen/pools/primary --lock protocols/audit_lock_v3.json --out OUT --tier primary --claim relative
python -m caac.pool_v1.crossmap protocols/v3_decision/qwen/pools/primary --lock protocols/audit_lock_v3.json --out OUT --tier primary --claim absolute
```
(`pools/legacy` for X3). Every report is deterministic for the same input.
