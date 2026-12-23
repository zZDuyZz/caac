# Pilot for Lock 7

Written on 2026-12-23, before any generation. This pilot is exploratory. It chooses one pair and a policy grid for Lock 7. Its results are kept and reported as a pilot, whatever they show.

## Questions
MMLU-Pro without mathematics, one question per shared opening of 120 characters: the 10,077 questions selected for Lock 6. `random.Random(20261223)` splits them once:
- `qids_pilot_1000.txt`: 1,000 questions, used here;
- `qids_confirm_9077.txt`: 9,077 questions, not given to any of the models below before Lock 7 is tagged.
Lock 6 audited other models on these questions. No response of the models below has been read by us on either part.

## Pairs
| small | parameters used per token | large | parameters used per token |
|---|---|---|---|
| gemma-4-26B-A4B-it | 3.8B | gemma-4-31B-it | 30.7B |
| Qwen3.6-35B-A3B | 3B | Qwen3.6-27B | 27B |
| gemma-4-E4B-it | 4.5B | gemma-4-31B-it | 30.7B |

Counts come from the model cards. The first two small models are mixtures of experts, whose cost per token on a real GPU is not proportional to the active parameters, so seconds per token are measured in the same runs.
The Gemma card gives MMLU-Pro scores of 82.6, 85.2 and 69.4 for the three Gemma models; the pairs were picked with these published scores in view.

## Runs
vLLM 0.32.0, thinking off, at most 4,096 new tokens. Small models: draw 0 greedy and three samples (temperature 1.0, top_p 0.95). Large models: greedy. The generator never opens the file with the reference answers.
Grade: the last "answer is (X)" of a finished reply equals the reference letter. A reply that is cut or has no letter is wrong and casts no vote.

## Rule for the choice, fixed now
1. A pair qualifies if some policy with an estimated chance of GO of at least 0.90 on 9,077 questions exists at eps 0.02 and s 0.20, with cost by parameters.
2. Among qualifying pairs, one that also saves at least 20% by measured GPU time with the same policy goes first.
3. After that, the pair whose small model alone errs more than 2 points above the large one goes first, because there the vote does the work.
4. Remaining ties: the higher estimated chance.
5. If no pair qualifies, Lock 7 is not opened and the pilot is reported as it is.
