# Three checks on wrong labels (exploratory, 2026-12-22)

1. **What was run?** (1) A correction of the NO-GO quality leg for a grader that works against the policy, checked by simulation. (2) How much leniency
   to the small model the 690 GO of the public map survive. (3) The MMLU part of RouterBench audited with the labels of MMLU-Redux 2.0.
2. **With what?** `DECISION_label_checks_before_run.md`, hashed before the runs (`DECISION_hash.txt`). Lock v3 and the audit code are unchanged.
3. **What came out?** (1) Wrong rejections up to 95.5% at eps, at most 0.55% at eps''. (2) 612, 517 and 395 of the 690 GO pass at a = 0.02, 0.05, 0.10.
   (3) 54 of 55 verdicts stay; gpt-3.5-turbo to claude-v1 moves from GO to INCONCLUSIVE. All five predictions held.
4. **What does it change?** No verdict of the paper. The pair that moves is the only MMLU GO of the full RouterBench run that is not a price fact.
5. **Reproduce** (from the repository root, `PYTHONPATH=src`): `check1_nogo.py`; `check2_map.py POOLS_DIR` (the pools of the map, built by `caac.pool_v1.adapters`); `build_redux.py ROUTERBENCH.pkl MMLU_REDUX_DIR OUT`,
   then in OUT `python -m caac.pool_v1.crossmap NAME --lock protocols/v3_decision/rb/audit_lock_v3_n4rb.json --out out_NAME --tier primary --claim relative`
   for NAME in original, dropped, regraded, and `check3_redux.py OUT`. The data are not redistributed here.

Notes: RouterBench shuffles the options of
MMLU, so questions are matched by the set of options and letters are mapped by option text. The simulation was vectorised for speed; it asserts equality with the
audit's own functions on samples.
