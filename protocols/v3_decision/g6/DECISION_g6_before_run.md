# G6: does "collect Q questions and the GO comes" hold when the truth is known? — written BEFORE any run

Date: 2026-11-30. Nothing in the audit, the lock or the map is changed. Repository at c1977f7 (floorfix applied;
it changes report wording only).
Known before: M4 (subsamples without replacement of the real pools, full pool as stand-in truth): a "reachable"
estimate came true in 66% of checkable runs (target 80%); G7: near the boundary 11-12%, one to three standard
errors inside the claim 78-81%. M4 cannot separate two causes: the full pool is itself a sample (its own verdict is
uncertain near the boundary), and the selection of the best policy on the pilot (winner's curse).

## Bootstrap worlds (truth known exactly)
For a configuration with full question set F, the world is the empirical distribution of F: a question is drawn
uniformly from F WITH replacement (draw j of question q gets the id q#j). The truth of every candidate policy is
then known exactly: Delta_pi = mean over F of (err_pi - err_big), saving_pi = 1 - sum C_pi / sum B over F, both
from the official replay; the claim holds for pi iff Delta_pi <= eps and saving_pi >= s (eps 0.02, s 0.20). The
configuration (policy grid, cost measure, lock) is built once from the full pool with the official M4 code path
(m4_run._build) and kept fixed, as in M4. Reports are made by the official make_report.

## Configurations and draws (fixed now)
- Configurations: the 2,807 M4 configurations ordered by sha256("g6|" + config_id); the first 300.
- Pilot sizes n0 in {250, 500}; R = 5 pilots per configuration and size; pilot rng
  random.Random(int(sha256("g6|" + config_id + "|" + n0 + "|" + rep)[:16], 16)); n0 draws with replacement.
- Follow-up of each pilot report:
  - GO: correct iff the chosen policy meets the claim in truth. Wrong GO counted.
  - NO-GO: wrong iff some candidate meets the claim in truth.
  - INCONCLUSIVE, reachable, Q = questions_needed <= 20,000: the pilot plus Q - n0 fresh draws (rng with the
    extra tag "ext"), audited; record the verdict. Q > 20,000: "beyond cap" (counted, not run).
  - INCONCLUSIVE, unreachable: whether some candidate meets the claim in truth.
- True margin of the configuration at size n (as in G7, but on the truth): for each policy
  min((eps - Delta)/(sd D/sqrt n), mean d/(sd d/sqrt n)), sd over F; configuration margin = max over policies.

## Reported (whatever it shows), for n0 = 250, 500 and both
- wrong GO / all GO, wrong GO / runs on configurations where the claim is false (with Clopper-Pearson 95%);
- wrong NO-GO / all NO-GO;
- share of reachable extensions that reached GO (target 0.8), overall and by true-margin band at size Q
  ((-inf,-1], (-1,1), [1,3), [3,inf)); number beyond cap;
- share of "unreachable" whose claim is true in truth.
Predictions written now: (1) wrong GO <= delta overall and in every margin band. (2) Reachable extensions reach GO
less often than 0.8 overall (selection on the pilot), and the rate rises with the true margin; within one standard
error of the boundary it is far below 0.8. (3) Wrong NO-GO is 0.
Runs on the authors' machine (estimated well over 30 minutes on 2 cores). Nothing is tuned and nothing is selected.
