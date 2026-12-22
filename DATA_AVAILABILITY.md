# Data availability

Every table in the paper is computed from pools in the `caac-pool v1` format (`meta.json` + `rows.jsonl.gz`).
The code, locks, decision files and results are in this repository. The raw pools are not: `.gitignore` excludes
`*.json.gz`, and the public pools belong to other groups. This file says where each pool comes from, how to get the
same bytes, and how to check them.

`data_manifest.json` lists the sha256 of every file of every pool used. Check a directory with

    python scripts/verify_data.py data_manifest.json POOLS_DIR --group public_pools
    python scripts/verify_data.py data_manifest.json STUDYB_DIR --group studyb_pools

The command exits with code 0 only if every file is present and identical. A pool whose hash differs is a different
pool: the reports are byte-identical only for identical inputs (check C0 of M4).

## 1. Public pools (cross-source map s5, M4, G6, G7)

Eleven pools with at least 1,000 questions common to a model pair; 2,807 configurations in M4, 6,031 in the full map.

| Pool | Source | Rows |
|---|---|---|
| `lrb_arcc_test`, `lrb_bbh_test`, `lrb_finqa_test`, `lrb_korbench_test`, `lrb_livecodebench_test`, `lrb_medqa_test`, `lrb_meld_test`, `lrb_mmlupro_test_1000`, `lrb_mmlupro_test_3000`, `lrb_winogrande_valid` | LLMRouterBench (Li et al., Findings of ACL 2026; code and data at github.com/ynulihao/LLMRouterBench) | 21,600 to 42,000 each |
| `lurume_mmlu_pro` | Hugging Face dataset `Lurume/llm-routing-response-bank` (files `meta.jsonl.gz`, `scores.jsonl.gz`) | 59,514 |

Each pool's `meta.json` records the source files it was built from, with their sha256 (field `source.files`), and the
adapter that turned them into the pool format (`src/caac/pool_v1/`, `protocols/v3_decision/s5/`). The sha256 of the
built pools are in `data_manifest.json` and in the header of every M4 run
(`protocols/v3_decision/m4/results/m4_header_v313.json`).

Rebuild: download the source files named in `meta.json`, check their sha256 against `source.files`, run the adapter,
then run `verify_data.py`.

The full map also uses the other LLMRouterBench pools, `lurume_gpqa_diamond` and the Large Language Monkeys pools, built by the same adapters.

### Public answers used by the registered cascades and the RouterBench study

| Data | Source | Used by |
|---|---|---|
| RouterBench 0-shot file | Hugging Face dataset `withmartian/routerbench`; code at github.com/withmartian/routerbench | `rb`, `rb_router`, `lock5` |
| GSM8K train and test | github.com/openai/grade-school-math | `lock5`, `confirm_b`, `confirm_c` |
| MMLU-Pro model outputs | github.com/TIGER-AI-Lab/MMLU-Pro, folder `eval_results`, commit f418b11 | `lock6` |

The sha256 of the files read by Lock 5 and Lock 6 are in `lock5/HASHES.txt` and `lock6/HASHES.txt` under `protocols/v3_decision/`.

## 2. Study B pools (Phi-4-mini-instruct to phi-4)

Generated for this study on rented GPUs (vLLM, greedy and 8 samples at T = 1.0; protocol in
`protocols/v3_decision/confirm_b/PREREGISTRATION.md`). GSM8K test (1,319 questions), MATH-500 (500), ARC-Challenge
(1,172), split once by seed 20261202 into H1 (audit) and H2 (validation). Six pool directories (`H1/` and `H2/` times
three benchmarks); their hashes are in `data_manifest.json` under `studyb_pools`. The ARC `meta.json` files carry the
grader relabel of `DEVIATION_B5.md`.

The graded rows of the GSM8K audit half (no question text) are in `examples/pools/phi_gsm8k`.

Status of the rest: held by the authors, not yet released. Whether and where they can be released depends on the terms of the
benchmark items they contain (section 4); until that is settled, `scripts/` and the hashes allow checking any copy
a reader obtains from us.

## 3. Qwen pools

`protocols/v3_decision/qwen/pools/` holds the Qwen3.5 pools in the repository (rows only; they carry no gold
answers or raw answer strings). The label audit of the Qwen pools used the raw generations, which are not in git;
their sha256 are in `protocols/v3_decision/qwen/pool_files_sha256.txt`.

## 4. Licences and terms (what is established and what is not)

| Item | Terms | Status |
|---|---|---|
| This repository (code, locks, decision files) | MIT | `LICENSE` |
| GSM8K, MMLU-Pro | MIT | as declared on their dataset cards (reported by a third-party survey, to be re-checked on the cards before release) |
| ARC | CC BY-SA 4.0 | same status |
| MMLU-Pro model outputs | Apache-2.0 (licence file of the code repository) | read |
| RouterBench | MIT (licence file of the code repository; none on the dataset card) | read |
| MATH-500, Phi-4-mini-instruct, phi-4 | Models: MIT (recorded in `candidates.json`); MATH-500: not yet checked | open |
| LLMRouterBench data | the repository declares a licence badge; its terms for redistributing the response tables were not read | open |
| `Lurume/llm-routing-response-bank` | licence not read | open |

Until the open rows are closed, the repository does not redistribute any third-party pool; it distributes only
hashes, adapters and results derived from them (per-configuration verdicts, which contain no question text).

## 5. What is redistributable today

- All code, locks, preregistrations, deviation files, hashes and result tables: yes (MIT).
- Per-configuration maps (`s5/map_rel313.jsonl`), M4 and G6 runs: yes; they hold verdicts and summary statistics.
- Raw pools: only after the terms above are settled.
