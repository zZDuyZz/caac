# Addendum to DECISION_g2345_before_run.md (sha256 72b8710e...) — written before any run, to fix details the design
left open. Nothing has been run.
- G2 "two-policy worlds": the target policy plus the decoy (c, q, a, b) = (1, 0.40, 0.03, 0.035) of W1 scenarios
  S3/S4 (meets the quality leg, fails the saving leg: saving 0.067 with uniform costs). In the grid, c is
  (q - s - 0.1) E[B]/E[A] (c = 0 allowed); cells with c < 0 or b > 0.97 are skipped and counted. The saving-boundary
  family uses c = 1 and q = s (1 - g) + E[A]/E[B].
- G5 (c): z_q = (eps - mean D)/(sd D/sqrt n), z_s = mean d/(sd d/sqrt n), population sd, on the same data; ties to
  the lower index. (d): halves are the first and second n/2 columns in the audit order; the reported policy is the
  first GO in the order first half, second half, all. (b): the F2 choice if F2 says GO, otherwise H1's.
- Seeds: int(sha256(tag + "|" + world + "|" + n + "|" + rep)[:15], 16); a world's name lists its parameters.
- Costs share E[A] = 1, E[B] = 3 and the caps of W1 (`sim_rel`).
