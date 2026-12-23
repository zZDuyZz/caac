# Checks added for the paper (ceilings, tolerances, thresholds, prices)

Every number these scripts produce is in one of the result files of this folder, and `support/check_claims.py`
recomputes the paper's numbers from those files. The scripts are here to show how the files were made.

| Script | Writes | Paper |
|---|---|---|
| `checks.py` | `ceiling_checks.json` (ceilings of the registered pairs, test at the boundary, power) | App. B.2 |
| `ceil_r2.py` | R2 ceiling on the grades corrected by reading (`ceiling_checks.json`, key `R2_corrected`) | App. B.2 |
| `map_ceiling.py`, `fast.py` | `map_ceiling.json` (the ceiling test on the public map) | Table 4, App. B.2 |
| `tolerance.py`, `tolerance_r2_corrected.py`, `tolerance_r4.py` | `tolerance.json` (grading tolerance of each GO) | Table 5, Sec. 6.3 |
| `sens1.py`, `sens4.py` | `threshold_checks.json`, `s1.txt` to `s4.txt` (other values of delta, epsilon) | App. D.2 |
| `price_tol.py` | `price_tolerance.txt` (cheap-model prices up to 3.5 times the list) | App. D.2 |
| `frontier.py`, `fig_frontier.py` | `frontier.json`, Figure 9 (saving ceiling against the tolerance eps for R1 to R3) | Fig. 9 |

`lib/` holds the helper modules they share (`r2grades.py` rebuilds the R2 grades corrected by reading).

Inputs. The scripts read pools that are built, not stored, in this repository. Set two folders:
- `CAAC_WORK`: holds `ver/l4re_full/phi_gsm8k` (the Lock 4 pool regraded with Math-Verify), `lock5/open/rbg_gsm8k` and
  `lock5/re_anyw/rbg_gsm8k` (Lock 5, built by `protocols/v3_decision/lock5/build5.py`), `lock6/open/mmp_mmlupro`
  (Lock 6, built by `protocols/v3_decision/lock6/build6.py`) and, for R4, `live1_out` of live run 1.
- `CAAC_POOLS`: the 39 public pools of `support/pools.csv`, converted to the pool format (default `$CAAC_WORK/allpools`).

Example: `CAAC_WORK=/data/caac python protocols/v3_decision/ceiling/ceil_r2.py` prints
`R2 corrected: ceiling 0.93 perfect 0.9195385595080212`.
