# Lock 5 analysis
Opened once on 2026-12-22, 08:39 (UTC+7), after the tag `lock5-freeze` (commit d51f746) was public. Pool sha256 (rows.jsonl.gz):
68f14849b5faf383603f5c371c0f64aece9ba8d7991f6c00fe50fa656620c66d
- `registered/`: the registered analysis. GO, S* 50%, cascade 1,034 errors, GPT-4 1,162. All five predictions held.
- The registered grade (last number of the response) fails 833 right answers of GPT-4. The three other folders regrade all models after the opening:
  `sentence/` (reference in the last sentence) GO, excess +1.1 points; `anywhere/` GO, +1.1; `source_rating/` (RouterBench rating at least 0.75) INCONCLUSIVE, +1.0.
- `decisive.json`: the served questions that decide the sentence rule. An LLM assistant read kinds `sent_only` (83, two wrong: indices 37 and 52) and `help` (46,
  GPT-4 right on 3). After these corrections: 414 errors against 326, excess 1.2 points, p = 0.00013 at level 0.025.
