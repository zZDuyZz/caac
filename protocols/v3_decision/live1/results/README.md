# Live run 1: results

Run on 2026-12-23 at tag `live1-freeze`. One run, no deviation. `live1_result.json` is the output of the registered
`analyze_live1.py`; a rerun of that script on these files gives the same numbers.

- Policy 215 errors, phi-4 alone 188, on 3,973 questions (excess 0.68 points). H1, H2 and H3 are GO. All four predictions held.
- Saving in output tokens weighted by parameters: 39.7%. In raw tokens: -90.7%.
- GPU time with 64 questions in flight: 287.2 s against 214.1 s, 34% more than phi-4 alone.

`live1_descriptive.json` comes from `../describe_live1.py`, written after the run: token-time ratio, break-even ratio, energy.
`policy.jsonl.gz` and `big_only.jsonl.gz` hold every answer. `../../live1_load/` measures why the GPU time went up.
