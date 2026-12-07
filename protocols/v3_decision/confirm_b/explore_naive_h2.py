"""EXPLORATORY (not preregistered): replay on H2 the policy the naive rule chose on H1.
Uses replay_h2.validate_one unchanged. Usage: python explore_naive_h2.py H1_OUT H2_POOLS --lock LOCK --out FILE"""
import argparse, json, sys
from pathlib import Path
import replay_h2 as R
from caac.pool_v1.lock import load_lock
ap = argparse.ArgumentParser(); ap.add_argument("h1"); ap.add_argument("h2"); ap.add_argument("--lock", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args(); L = load_lock(a.lock)
res = []
for ln in (json.loads(x) for x in open(Path(a.h1) / "map.jsonl", encoding="utf-8")):
    if ln.get("naive_go"):
        ln = dict(ln, chosen=ln["naive_policy"])
        res.append(R.validate_one(ln, Path(a.h2), Path(a.lock), L))
json.dump({"exploratory": True, "note": "policy chosen by the naive rule on H1, replayed on H2", "results": res}, open(a.out, "w"), indent=1, sort_keys=True)
for r in res:
    print(r["pool"], r["measure"], r["policy"], "n", r["n_h2"])
    print("  Delta", r["relative"]["delta_hat"], r["relative"]["interval90"], r["relative"]["claim_delta_le_eps"])
    print("  saving", r["saving"]["saving_hat"], r["saving"]["interval90_bootstrap"], r["saving"]["claim_saving_ge_s"])
