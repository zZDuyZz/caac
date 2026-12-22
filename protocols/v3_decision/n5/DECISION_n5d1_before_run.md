# N5-D1: grading-noise injection on real pools (design, written before any run)

Question. When the grades of a real pool are wrong in a known way, how often does the audit's verdict change, and how often is a GO wrong?

Data. The first 200 configurations of the 2,807 M4 configurations in their hash order (relative claim, eps=0.02, s=0.20, delta=0.10, lock v3, mode fixed-n F2, whole pool as the audit set). Truth proxy: the clean full-pool labels. A policy is "feasible" if on clean labels its excess error <= 0.02 and its mean d >= 0.

Noise (applied to the graded generations, independently per generation; answer keys and costs are untouched):
 S  : every grade flipped with probability f (symmetric)
 Ls : a wrong generation of the SMALL model graded correct with probability f (lenient to the small model)
 Lb : a wrong generation of the LARGE model graded correct with probability f (lenient to the large model)
f in {0.02, 0.05, 0.10}; seeds 0,1,2; plus the clean run. 28 audits per configuration.

Outcomes per (kind, f), over configurations x seeds:
 (1) share of runs whose verdict differs from the clean verdict, by transition (GO, INCONCLUSIVE, NO-GO);
 (2) wrong GO: a GO whose chosen policy is infeasible on clean labels, as a share of runs on configurations with no feasible policy;
 (3) lost GO: clean GO that is no longer GO.

Predictions (fixed now).
 P1 S: wrong-GO share <= 0.10 at every f, and below 0.02 at f=0.02.
 P2 Ls: wrong-GO share rises with f and exceeds 0.10 at f=0.10 on configurations with no feasible policy that are within 3 SE of the boundary; pooled over all infeasible configurations it stays below 0.10.
 P3 Lb: wrong-GO share <= 0.01 at every f; lost GO share rises with f.
 P4 Verdict stability: at f=0.02 at least 90% of runs keep the clean verdict for every kind.
A prediction that fails is reported as failed. No parameter is changed after the first run.

## Stage 2 (added after stage 1, before stage 2 ran)
Stage 1 (200 configurations) gave: P1 held, P2 FAILED (wrong GO 0/69 near-boundary runs for Ls at f=0.10, predicted above 0.10), P3 held, P4 held. Only 69 runs (23 configurations) were near the boundary, too few to test P2. Stage 2 repeats the same design, unchanged, on all 2,807 configurations (the first 200 reproduce stage 1). P2 is judged on stage 2 with the same definition; stage 1 failure stays on record.
