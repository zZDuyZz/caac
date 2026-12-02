# SALT: verdict stability under the question-id labelling

Design and expectations: `DECISION_salt_before_run.md` (hash in `DECISION_salt_hash.txt`), written before the run.
Nothing in `src/` or the lock is changed.

Commands (K = 20 labellings, 18 workers):

    python protocols/v3_decision/salt/salt_stability.py . D:\caac_m4\pools_m4 D:\caac_m4\MAP.jsonl OUT 20 18 primary
    python protocols/v3_decision/salt/salt_stability.py . D:\caac_m4\pools_m4 D:\caac_m4\MAP.jsonl OUT 20 18 secondary 1000

Two points that differ from the DECISION text, stated here as they happened:

1. The DECISION says the primary tier is all 64 configurations. The default filter (n >= 1,000 questions) ran only 30 of them
   (34 of the 64 have fewer than 1,000 questions). The primary tier was therefore run with `salt_stability_nmin.py`
   (`SALT_NMIN=100`), which only lowers that filter; the result `primary64/` holds all 64 configurations (minimum n = 121).
2. The secondary tier is a seeded random subset of 1,000 of the 5,791 secondary configurations (sha256 of `salt|config_id`, first 1,000),
   run with the same `SALT_NMIN=100`; 545 of the 1,000 have n < 1,000.

Results: `primary64/` and `secondary1000/` (`salt_stability.json` per configuration and salt, `salt_stability_summary.json` per tier).
The lock is a draft: results are not pre-registered.
