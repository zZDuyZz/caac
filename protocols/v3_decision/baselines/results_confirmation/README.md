# Baselines on the fresh draws of the confirmation (seed tags bl3 / BL3)

These files give the rows B1, B3, B5, B6 and B7 of the paper's table of standard rules. `../results/` holds the first run (tags bl / BL), whose numbers differ in the last digits.
The two rows for CAAC come from `../../relative_rounds/v311/results/`, on the same draws. (The key `caac` in these files is the older test of lock v3-8 and is not used in the paper.)
Run on 22 December 2026 with `../bl_confirm.py`, which calls bl_w1.py and bl_w2.py unchanged: X0 mismatches 0 of 2,807; every entry equals the one in the paper.

    python bl_confirm.py w1 1000 OUT/bl_w1_1000_bl3.json 2
    python bl_confirm.py w2 POOLS_M4 MAP_REL38.jsonl OUT 2
    python bl_analyze.py OUT/bl_w1_1000_bl3.json OUT OUT/bl_summary_bl3.json
