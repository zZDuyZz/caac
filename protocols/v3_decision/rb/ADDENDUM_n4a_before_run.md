# Addendum to DECISION_n4a (sha256 76932333...93f6a), written before the audit run
- GSM8K excluded (scores 0, 0.25, 0.5, 0.75, 1; not 0/1). Pools: arc_challenge, hellaswag, mbpp, mmlu, winogrande (275 configurations = 55 pairs x 5 pools).
- No token counts exist. Cost is stored as out_tokens = round(cost_usd x 1e8), in_tokens = 0, so the official usd bound c_max equals the largest observed cost of the pair.
- Lock: copy of protocols/audit_lock_v3.json (repo commit 9e18aff) with source rb added: measure usd only, pairs = every (cheaper, dearer) pair by mean cost over the full 0-shot file (price per token is constant after the encoding, so the lock's price rule cannot order them). Hash of the copy in lock_hash.txt. Nothing else changed; src is unchanged.
- Run: PYTHONPATH=src python3 -m caac.pool_v1.crossmap POOLS --lock LOCK --out OUT --tier primary --claim relative
- P2 of the first file cannot be checked (GSM8K excluded).
