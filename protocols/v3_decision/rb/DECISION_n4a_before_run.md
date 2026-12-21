# N4a: audit of RouterBench (0-shot), written before any pool is built or audited

Data: withmartian/routerbench, routerbench_0shot.pkl (36,497 prompts, 11 models, one answer per model and prompt, 0/1 performance, USD cost per answer).
Status: exploratory, not pre-registered (the lock v3 is the draft lock).

Pools (one per benchmark): grade-school-math (GSM8K), hellaswag, arc-challenge, winogrande, mbpp, and mmlu (all mmlu-* subjects together, group = subject).
Only benchmarks whose performance is 0/1 for every model are used; correct = performance == 1.
Cost: cost_usd = total_cost of the answer, as reported by the source. No token counts exist; the cost cap is the largest observed cost per model and pool, and the report states it.
Claim: relative, epsilon 0.02, s 0.20, delta 0.10, fixed-n mode, the lock's rules; official code of the repository at commit 9e18aff, run through caac.pool_v1.crossmap, tier secondary (every cheaper-to-dearer pair by price).
Policies: whatever the tool derives from one answer per model (no confidence signal, no samples): the small model alone, the big model alone and their combinations the tool allows at this level.
Nothing is changed after the first run.

Predictions (written now):
P1 At least one configuration is GO.
P2 No pair with a small model of the Llama-2/Mistral class (mistral-7b-chat) against gpt-4-1106-preview is GO on GSM8K.
P3 The point-estimate rule says GO in more configurations than the audit.
P4 More than half of all configurations are NO-GO or INCONCLUSIVE with a question count that cannot be reached with the pool size.
Not covered: router baselines (RouteLLM, MARC), which need a trained scorer or a confidence signal that this data does not have.
