# CAAC: certifying cost-aware adaptive computation

Code, locks and results for the paper "CAAC: Certifying Cost-Aware Adaptive Computation for Efficient LLM Reasoning".

A small model answers first and a large one takes the questions the small one cannot handle. **CAAC-Audit** asks whether the
evidence suffices to deploy such a policy. It replays a declared set of policies on a table of graded generations, trains nothing, and returns

- **GO**: some policy loses at most `eps` in accuracy against the large model and saves at least a fraction `s` of its cost,
- **NO-GO**: no declared policy does, or
- **INCONCLUSIVE**: the data do not decide; the report estimates how many more questions would, or says that no candidate looks able to reach GO.

A false GO and a false NO-GO each have probability at most `delta` in finite samples, under the conditions listed in the paper (C1 to C4).

## Install and test (CPU only)

```bash
pip install -e ".[dev]"
python -m pytest -q
```

## Reproduce the running example (about four minutes)

`examples/pools/phi_gsm8k` holds the 11,862 graded generations of Phi-4-mini and phi-4 on 659 GSM8K questions.

```bash
python -m caac.pool_v1.crossmap examples/pools --lock protocols/v3_decision/confirm_b/audit_lock_v3_studyB.json --out out_example --tier primary --claim relative
```

`out_example/map.jsonl` then says INCONCLUSIVE at lambda 3.9 (36,000 questions needed) and NO-GO at lambda 1. `out_example/reports/` has the full reports.

## Check every number of the paper

```bash
python support/check_claims.py
```

recomputes each number listed in `support/claims_main.json` from a result file of this repository (standard library only).

The submitted paper has a shortened appendix; `support/extended/caac_extended.pdf` is the version with the full appendix, and 90 of the 378 numbers appear only there.

## Audit your own data

`examples/README.md` describes the input: one row per generation with `qid, model, draw, correct`; more columns unlock more analyses. Then

```bash
caac validate mypool
caac audit mypool --config config.json --out report.json --md report.md
```

Fix the configuration before you look at the audit data.

## Where things are

| Path | What it is |
|---|---|
| `src/caac/pool_v1/` | validator, adapters, replay, the audit (`audit.py`), evidence gap, certified saving, report, cross-source map |
| `protocols/audit_lock_v*.json` | the three locks of the public map; v3 is the final one |
| `protocols/v3_decision/` | one folder per study: decision file and hashes written before the run, scripts, results |
| `support/` | the list of claims, its checker, the figures (`support/figures`), small side computations |
| `examples/` | input template and the example pool |
| `DATA_AVAILABILITY.md`, `data_manifest.json` | sources, licences and hashes of the data that are not in the repository |

Paper section to folder (under `protocols/v3_decision/`):

| Result | Folder |
|---|---|
| Public map of 5,855 configurations, certified saving | `s5`, `m4`, `ua`, `checks_1222` |
| Synthetic worlds, bootstrap worlds, held-out questions | `relative`, `relative_rounds`, `g6`, `m4` |
| Standard rules, MARC | `baselines`, `marc` |
| Clusters, worst cases, candidates, relabelling | `g1`, `g2345`, `salt` |
| Evidence gap, sample size, lower bound, two-stage selection | `r4c`, `a2_need_sim`, `n2` |
| Grading errors, label reading | `noise`, `noise_strict`, `n5`, `platinum`, `lock4_labels`, `confirm_b` |
| Phi-4-mini to phi-4 (registered design) | `confirm_b`, `checks_1222` |
| Registered confirmation at eps 0.05 (tag `lock4-freeze`) | `confirm_c`, `confirm_c_analysis_mv` |
| Registered voting cascade on GSM8K questions (tag `lock5-freeze`) | `lock5`, `lock5_analysis` |
| Registered voting cascade on MMLU-Pro (tags `lock6-freeze`, `lock6-freeze-2`) | `lock6`, `lock6_analysis` |
| RouterBench, trained router | `rb`, `rb_router` |
| Qwen3.5-2B to 9B | `qwen` |
| Live run of R1's policy on 3,973 new GSM8K questions (R4) | `live1` |
| Live run in GPU time, small model asked once (R5) | `live2` |
| Qwen3.6 MoE to dense on MMLU-Pro, GPU time (R6, registered) | `lock7_pilot`, `lock7`, `lock7_esc` |
| Staged live run (live run 3) | `live3` |
| Saving ceiling, tolerance of each GO, other values of delta and eps (Figure 9) | `ceiling` |
| Blind re-grading of R1 (404 answers) | `blind_r1` |
| Label reading, LLM judges, checks of 22 December | `reader_check_1222`, `label_checks_1222`, `llm_judge_1222`, `checks_1222` |

Decision files are kept as written, including predictions that failed (three one-word edits for anonymous review are listed in `deviations.md`, with the old and new hashes); `deviations.md` lists what changed after a registration. Some analysis scripts read
data from a working folder written as `/path/to/work` or `CAAC_WORK`; set it at the top of the file.

## Earlier study

`src/caac/pool/`, `outputs/`, `qids/` and the scripts in the root folder (`build_pool.py`, `certify.py`, `session2_*.sh` and others) belong to an earlier
study of a trained controller. The paper uses only their pool generation and grading code.

## License

MIT (see `LICENSE`).
