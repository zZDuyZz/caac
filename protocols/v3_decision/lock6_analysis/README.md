# Lock 6: result (opened 22 December 2026, 09:19 local time, after tag lock6-freeze-2)

**GO.** The unanimous policy (three cheap models agree, otherwise GPT-4o) errs on 2,656 of 10,077 questions against 2,601 for GPT-4o alone (+0.55 points), p = 3.7e-10 against 0.0143, S* = 40% (estimate 41.7%).
All five predictions held. Secondary runs S1 to S4 and the run without the 6 questions of deviation L6-1 are GO as well. By subject the excess is above 2 points in law (2.10) and "other" (2.28); on original MMLU
questions it is 1.52, on new ones -0.64 (descriptive).

- `map.jsonl`, `summary.json`, `report_main.json`: official output of `caac.pool_v1.crossmap`.
- `lock6_summary.json`: every policy in the main and the five secondary runs.
- `analysis6.json`: independent replay without the audit code (analyse6.py), by subject and source. It counts the same errors as the audit.
- `arc_check.json`: the ARC rows of Study B recomputed on 22 December 2026 from the stored generations and the official ARC-Challenge test file; all agree with the paper.
The six questions of L6-1 are not visible in the pool; `build6.py` stops on them and `build6b.py` uses the later reference.
