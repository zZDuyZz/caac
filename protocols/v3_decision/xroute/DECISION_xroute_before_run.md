# xRouteBench as a third-party pool — written BEFORE any audit

Date: 2026-12-01. Only the structure of the files was read (schema, counts, metric names, the set of performance values per metric,
token ranges, price table); no per-model correctness and no verdict was computed. Code: repository content of commit 25b77a5
(lock v3-13, draft, hash 57cb9bb5...). Nothing in `src/` or the lock changes. This study is exploratory and outside the lock and the map.

## Question

Can a pool released by a third party, in a different layout and with 2026 models, be brought into CAAC-Pool without loss, and what does
the audit say about it? It shows how the input standard meets unseen data; it is not a new benchmark of models.

## Data (fixed now)

xRouteBench (ulab-ai, Hugging Face, arXiv 2608.06867), config `llmrouter_generic` (train and test) and `llm_candidates` (prices).
sha256: test.parquet cc7f33f0...78f4, train.parquet 6ae53d6b...a7ef, candidates.parquet ba721465...541f. The card states no licence.
Every query was run on all 18 candidate models (checked: 18 models for every query). 

## Conversion (fixed now)

- One pool per `task_name`; train and test rows are combined (the router split is not used by an audit).
- Only tasks whose metric is binary: GSM8K, MATH, code_eval, em_mc (their performance values are exactly 0 and 1). The task `squad`
  (metric f1_score, 621 distinct values) is left out because the standard takes 0/1 grades; no threshold is invented.
- Question key: (task_name, embedding_id), because `task_id` is empty for 7 of the 13 tasks. A later copy of an identical (task_name, query text)
  is dropped (the first in the order train, test, then by embedding_id); the number dropped is reported, because duplicates break independence.
- Row: qid = task_name + ":" + embedding_id; model; draw 0; correct = (performance == 1.0); out_tokens, in_tokens as given;
  finish "unknown"; cost_usd = in_tokens x input_price/1e6 + out_tokens x output_price/1e6 from `llm_candidates`.
  Rows with an empty response (output_tokens 0) stay as they are: billed for the prompt, graded by the source.
- meta.json: caac-pool v1; grader kind "other", name "xRouteBench evaluator (by the source)"; answer_equivalence "none"; answer_keys false;
  caps by the lock's structural rule (the smallest power of two at least the largest output_tokens of the model on the pool).
- A pool with fewer than 100 questions is dropped (none expected).

## Audit (fixed now)

- Pairs: the lock's secondary rule where parameters are not listed in the lock: ordered pairs (small, big) with a strictly higher median billed price
  per token for big; equal price gives no pair. n common questions must be at least 100.
- Cost measures: `usd` (c_max from the caps and the largest unit price, as the lock's rule) and `tokens_lambda1`.
- Claim: relative, the lock's audit parameters (eps 0.02, s 0.20, delta 0.10, design v3, default mode F2), the lock's policy grid
  (k = 1 because there is one draw and no answer keys; cuts from the caps). The report is made by the official `make_report`.
- Also recorded: the verdict of the naive point-estimate rule on the same data (`naive_go_relative`) and `validate` with its level and issues.

## Reported (whatever it shows)

Per pool and measure: configurations, GO / NO-GO / INCONCLUSIVE, the certified saving of the GO cases, the naive-rule GO count, the questions dropped
as duplicates, the validator result. All verdicts as they come, including NO-GO everywhere.

## Predictions written now

P1 every pool passes `validate` without an error. P2 no configuration raises an exception in `make_report`. P3 the share of GO is higher on the
multiple-choice tasks than on the math and code tasks. A failed prediction is reported as it is.

## Limits

Exploratory, one source, one provider setup (Together AI and NVIDIA NIM prices of the source's table); grades are the source's, not regraded;
the pool is not part of the lock's map and its counts are not added to the 6,031 configurations. We publish aggregate numbers and the adapter, not the data.
