# ODD: odd inputs

Design and expected outcomes: `DECISION_odd_before_run.md` (sha256 0f652a90...), hashed before the run; script hashes and the harness
changes made after a smoke are in `DECISION_odd_hash.txt`. Run (CPU, about 7 minutes with 2 workers):

    python protocols/v3_decision/odd/odd_suite.py . POOLS_DIR MAP_JSONL OUT_DIR 2

Results in `results/`: A 14/15 as declared; B 17/19; C: shuffle 24/24, extra model 24/24, cost x1000 5/5, rename ids 19/24.
Findings, none hidden: A01 an empty pool passes `validate` (two warnings, no error); B05 fails as declared only because under `tokens_params`
the big model is dearer by construction (lambda 2.7), with lambda 1 it is NO-GO 100/100; B07 is rejected by the tool (a cost above c_max
when tokens exceed the cap), B07b (clipped at the caps) runs; B03 (both models always wrong) gives GO 100/100 (the relative claim holds
vacuously); C2: renaming question ids changes the verdict in 2 of 24 configurations and the certified saving in 5, because the A/B split and the
test order are salted hashes of the id (audit.py in_half_a); C5: duplicating every question under new ids changes the verdict in 3 of 24
(one INCONCLUSIVE to GO), since the tool treats questions as independent.
