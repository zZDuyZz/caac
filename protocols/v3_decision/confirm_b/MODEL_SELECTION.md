# Study B, model selection (written and hashed before any generation)

Date: 2026-12-02. Purpose: choose two (small, big) pairs for a confirmatory audit without looking at any outcome.

## Rule
1. Candidates are listed in `candidates.json` (verified to exist on the Hugging Face Hub on 2026-12-02; licences recorded there).
   One small and one larger instruct model per vendor family. Qwen is excluded: the main study already uses Qwen3.5.
2. A pair is eligible if the big model's bf16 weights are at most 100 GB (one H200). Llama-3.3-70B (141 GB) is therefore not eligible.
3. Two pairs were drawn without replacement from the eligible families: `random.Random(int(sha256(candidates.json),16)).sample(eligible, 2)`,
   by `select_pairs.py`. The file is hashed and committed before the script is run for the record.
4. No accuracy, price or leaderboard position of any candidate was used to build the list or the rule.

## Draw (output of `python select_pairs.py`)
candidates.json sha256 b8328116e769440056c165ee017b1946328b06f9427d9b123d189bacaa387019; eligible: Gemma, Mistral, Phi.
- Pair 1: google/gemma-3-4b-it -> google/gemma-3-27b-it
- Pair 2: microsoft/Phi-4-mini-instruct -> microsoft/phi-4
If a drawn model cannot be run (licence not accepted, engine failure), the next draw from the same seeded order is used and the replacement is reported.

## Scope reduction for cost (decided 2026-12-02, before any generation and before any outcome)
Only the Phi pair is run. The Gemma pair needs an 80 GB GPU for the 27B model and the full study was estimated at about 10-25 USD of rented GPU;
the Phi pair fits a 48 GB GPU. The choice is by cost, not by outcome; the Gemma pair is listed as not run, and no result of it exists.

## Known limits
The candidate list was written by the authors, so the draw is random only within it. Mistral is the family left out by the draw, not by us.
