# LLM-judged pools of LLMRouterBench (exploratory, 2026-12-22)

1. **What was run?** The audit under lock v3 on SimpleQA, HLE and Arena-Hard, which the lock keeps out of the map (`--tier excluded`).
2. **With what?** The design and four predictions in `DECISION_llm_judge_before_run.md`, hashed before the run (`DECISION_hash.txt`).
3. **What came out?** 755 configurations: 118 GO, 98 INCONCLUSIVE, 539 NO-GO; the point-estimate rule says GO on 163. All predictions held.
   50 more configurations did not run (negative counts or costs in the source).
4. **What does it change?** Nothing on the map. It shows the audit on free-text answers, and how much judge leniency each GO survives.
5. **Reproduce:** build the pools with `scripts/convert_public.py`, run `python -m caac.pool_v1.crossmap POOLS --lock protocols/audit_lock_v3.json
   --out OUT --tier excluded --claim relative`, then `summarise.py`. `map_llm_judge.jsonl` is the map; the per-configuration reports are not kept.
