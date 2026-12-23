# SALT: stability of the verdict under the question-id labelling — written BEFORE any run

Date: 2026-12-02 (prepared 2026-12-01). Nothing below has been run when this file is hashed. Code: the repository at the commit
of the authors' choice with lock v3-13 (draft, hash 57cb9bb53e9d...). Nothing in `src/` or the lock is changed by this study:
the salt is an ordinary config field, and `salt_stability.py` only calls `make_report`.

## Question

The A/B split and the order in which the betting tests read the questions are salted hashes of the question ids
(`audit.py: in_half_a, _order`). Renaming the ids is therefore the same as changing the salt (ODD, C2: 2 of 24 verdicts and
5 of 24 certified savings changed). How often does the verdict, the reported policy and the certified saving S* depend on
the labelling? And what does a team gain by trying several labellings and keeping the best?

## Design

K = 20 labellings: salt 0 is the registered salt (`caac-audit-v1`), salts 1..19 are `salt-stability-01` ... `salt-stability-19`.
Relative claim, registered cell (eps 0.02, s 0.20, delta 0.10), every cost measure of the configuration, exactly as in the map.
Tiers: primary (64 configurations), all of them, K = 20. Secondary: a seeded random subset of 1,000 configurations
(sha256 of `salt|config_id`, first 1,000), K = 20. The same configurations and the same candidate grids as the map; only the salt changes.

## Declared expectations (reported as they come; nothing is edited after the run)

E1. Salt 0 reproduces the verdict of the map row in every configuration (the report hash is also compared and reported; it can differ if the map comes from another lock version).
E2. Primary tier: the verdict is the same for all 20 salts in at least 90% of configurations.
E3. Every flip involves INCONCLUSIVE; no configuration shows both GO and NO-GO.
E4. A team that tries the 20 labellings and keeps the best (any GO) obtains GO in more configurations than salt 0 does; we report the
    two counts, which measure the extra false-GO risk of shopping for labellings (the bound grows with the number of tries m).
E5. The range of S* over salts, per configuration, is reported (median and maximum); no expectation on size.

## Outputs

`salt_stability.json` (per configuration and salt: verdict, reported policy, questions needed, S*), `salt_stability_summary.json`
(per tier: constant / flip counts, flip types, flips with a GO, GO and NO-GO both seen, S* range, any-salt GO vs salt-0 GO).

## What the paper will say

The numbers as they come: share of constant verdicts, types of flips, S* range, and the cost of shopping for labellings. If E2 or E3
fail, the Limitations item and the odd-inputs appendix state it with the measured rate; if they hold, the item says the dependence
is bounded and measured. No change to the audit is made on the basis of this study without the authors' approval and a deviations entry.
