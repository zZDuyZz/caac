# A1c: MARC (arXiv 2611.20417) as a baseline on the CAAC relative claim

Design and predictions: DECISION_marc_before_run.md (sha256 in DECISION_marc_hash.txt), hashed before any MARC run.
Code (run with CAAC_REPO set; needs protocols/v3_decision/baselines and relative_rounds on the path): bl_marc.py (MARC-S, MARC-P), bl_marc_checks.py (X1 plain-loop equality, X2 simultaneous coverage), bl_marc_w1.py (14 synthetic scenarios, 300 draws), bl_marc_w2.py (seeded 300 configurations of the M4 map, 50 draws), bl_marc_w2b.py (v3-11 H1 and F2 on the same draws).
Results: marc_w1_300.json, marc_w2.jsonl, marc_w2b.jsonl, marc_checks.json.
Adaptation: MARC's contract margins are replaced by the claim's margins (eps - mean D; mean d / mean big cost). Not MARC as published.
