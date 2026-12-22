# A2: disagreement rate, two-stage selection, real pools (written before any run)
Main cell: relative claim, eps=0.02, s=0.20, delta=0.10, fixed-n tests of the audit (same formula, C port checked against audit.py).
Background known before writing: N2 gave 9,996 (one policy) and 22,983 (50 policies) questions at eps=0.02, theta=0.10 for the
quality leg at power sqrt(0.8). Two halves of 9,996 are fewer than 22,983, so with perfect selection a split would be slightly cheaper.
The paper now says that a split "needs far more"; that sentence rests on the Lock 2 simulation (absolute claim, cheapest-first selection).

E1. Smallest n with quality-leg power >= sqrt(0.8) when the policy errs eps/2 more, for eps in {0.02,0.05,0.10},
    theta=P(D!=0) in {0.05,0.10,0.20,0.40} (theta>eps/2), K in {1,50} (level 0.10/K). 2,000 repetitions per n, bisection to 2%.
E2. K=50 independent policies, theta=0.10, eps=0.02, all assumed to pass the saving leg. Worlds:
    near: one policy at eps/2, 49 at 1.5 eps; far: one at eps/2, 49 at 2.5 eps; all: 50 at eps/2.
    Rules: whole = every policy on all n at delta/50; split-margin = lowest mean D on half A, tested on half B at delta;
    split-cheapest = cheapest (random cost order) with mean D <= eps on half A, tested on half B at delta.
    n in {2,5,10,15,20,25,30,40} thousand, 1,000 repetitions; report correct GO and wrong GO.
E3. Real pools with n >= 10,000 (lurume_mmlu_pro, rb_mmlu, rb_hellaswag): every configuration that is GO on the full pool.
    Subsamples without replacement, n in {250,500,1000,2000,4000,8000}, 200 each; both legs; the same three rules with the declared
    grid; split-margin picks the largest smaller standardized margin of the two legs. Report the mean share of GO.
Predictions. P1: need grows with theta, close to proportionally for theta >= 0.10. P2: split-cheapest needs more questions than whole
in every E2 world. P3: split-margin is within a factor 1.5 of whole in the far and all worlds, and may need fewer. P4: on real pools whole
has at least the GO share of split-cheapest at every n. All results are reported; the sentence in the paper is changed to what E2 and E3 show.
