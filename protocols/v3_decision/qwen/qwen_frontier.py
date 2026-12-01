"""Descriptive summary of the replayed candidate grid per configuration (reads the reports of an audit output dir).
Usage: python3 qwen_frontier.py OUT_DIR OUT_JSON"""
import json, glob, os, sys
d, out = sys.argv[1], sys.argv[2]
res = {}
for f in sorted(glob.glob(f"{d}/reports/*.json")):
    r = json.load(open(f)); b = os.path.basename(f).replace("__Qwen3.5-2B__Qwen3.5-9B", "").replace(".json", "")
    P = r["R2_estimates"]["all_policies"]; big = r["R1_verdict"]["big_only_error"]; eps = 0.02; s = 0.20
    sm = [p for p in P if p["policy"].startswith("k1_tau1_cutnone")]
    ok_q = [p for p in P if p["delta_hat"] <= eps]
    ok_s = [p for p in P if p["saving"] >= s]
    both = [p for p in P if p["delta_hat"] <= eps and p["saving"] >= s]
    res[b] = {"n_policies": len(P), "big_only_error": big,
        "small_only": {k: sm[0][k] for k in ("risk", "delta_hat", "saving")} if sm else None,
        "n_obs_within_eps": len(ok_q), "n_obs_saving_ge_s": len(ok_s), "n_obs_both": len(both),
        "best_saving_among_within_eps": max((p["saving"] for p in ok_q), default=None),
        "min_delta_among_saving_ge_s": min((p["delta_hat"] for p in ok_s), default=None),
        "closest": r["R2_estimates"]["closest_to_go"]}
json.dump(res, open(out, "w"), indent=1, sort_keys=True)
for k, v in res.items(): print(k, json.dumps(v))
