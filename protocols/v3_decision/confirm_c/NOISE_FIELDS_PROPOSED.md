# Proposed new lock fields for label noise (NOT in the Lock 4 file; needs approval)

Adding them changes the lock schema and the audit input, so nothing is applied until approved.

noise_profile:
- level: N0 | N1 | N2 | N3 | N4 (evidence for the noise rate)
- c_GO: margin for the GO quality leg, audit at eps - c_GO (c_GO >= a_small + b_big)
- c_NG: margin for the NO-GO quality leg, audit at eps + c_NG (c_NG >= b_small + a_big)
- sampling_frame, sample_size, seed: for the hand-read sample (N2)
- delta_eta: error budget of the noise estimate (total error <= delta + delta_eta)

Rule: declared and hashed before the verdict is seen; the report states the level it relies on.
For Lock 4: default is N0 (declared clean), i.e. identical to the file in this folder. A Platinum re-grade is run afterwards as sensitivity only.
