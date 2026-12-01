# G1-R: auditing clusters as units — written BEFORE any run of it

Date: 2026-11-30. Known before: G1 part A results (g1_summary.json, sha256 in results_hash_g1.txt). With clusters
of 20 the wrong-GO rate exceeds delta = 0.10 at kappa = 0.1 (F2 max 0.200) and kappa = 0.2 (F2 0.448, H1 0.317);
with clusters of 5, or kappa = 0.05, it stays below delta. Nothing in the audit code changes.

## Remedy tested
When the pool says which cluster each question belongs to, audit clusters instead of questions: for every policy,
replace the per-question values D_i and d_i by their mean over each cluster, and run the same tests (F2 and H1 of
v311_methods.run_cands, same bounds lo, hi, same delta/|Pi|) on the k = ceil(n / m) cluster means, in the salted
hash order of the cluster ids. Cluster means of independent clusters are independent and bounded by the same range,
so the tests' assumptions hold again. This is an input transformation (an adapter), not a change of the tests.

## Run (fixed now)
Same worlds, grid, sizes, repetitions and draws as G1 part A (g1_w1.draw, seed tag g1c), so each repetition is the
same data audited two ways. Clusters with fewer than m questions (the last one) are kept as smaller units.
Reported, whatever it shows, per (kappa, m, mode): max wrong-GO rate over cells with Clopper-Pearson 95%, cells
above delta, pooled wrong GO where the claim is false, power where the claim is true; and the power lost against
the per-question audit at kappa = 0.
Predictions written now: (1) wrong GO <= delta in every cell at every kappa and m. (2) Power falls, more for m = 20
than for m = 5, because the audit sees n/m units.
