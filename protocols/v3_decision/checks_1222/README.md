# Checks of 22 December 2026

Numbers of the paper whose source files were not in the repository, recomputed from the pools with the final code.
- `phi_h1_map.jsonl`: the six Phi configurations on H1, official crossmap output with the Study B lock.
- `arc_check.json`: the ARC-Challenge rows, regraded from the stored generations with the official test file.
- `primary_go_savings.json`: S* and point saving of the six primary GO of the public map, final lock v3.
- `absolute_claim_counts.json`: verdict counts of the absolute claim without the Monkey pools, from `../ua/certsave.jsonl.gz`.
- `phi_h1_gsm8k_*`: the running example of the paper (Phi-4-mini to phi-4 on GSM8K, audit half H1): the audit reports at lambda 3.9, lambda 1 and eps 0.05. Its input rows are in `examples/pools/phi_gsm8k`.
- `need_summary.json`: the questions asked for by the INCONCLUSIVE audits of the real configurations (figure on the evidence gap).
Every number of the paper that `support/claims_main.json` lists can now be recomputed from a file in this repository.
