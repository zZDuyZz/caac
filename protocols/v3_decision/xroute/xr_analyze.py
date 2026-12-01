import json, sys, collections, statistics
rows = [json.loads(l) for l in open(sys.argv[1])]
MC = {"arc_challenge", "boolq", "commonsense_qa", "hellaswag", "mmlu", "mmlu_pro", "openbook_qa"}
MATHCODE = {"gsm8k", "math", "aime_2020_2024", "human_eval", "mbpp"}
def blk(rs):
    c = collections.Counter(r["verdict"] for r in rs); n = len(rs)
    go = [r for r in rs if r["verdict"] == "GO"]
    ng = sum(1 for r in rs if r["naive_go"])
    ngbad = sum(1 for r in rs if r["naive_go"] and r["verdict"] != "GO")
    ss = [r["S_star"] for r in go if r["S_star"] is not None]
    return {"n": n, "GO": c["GO"], "NO-GO": c["NO-GO"], "INCONCLUSIVE": c["INCONCLUSIVE"], "other": n - c["GO"] - c["NO-GO"] - c["INCONCLUSIVE"],
            "go_share": round(c["GO"] / n, 4) if n else None, "naive_GO": ng, "naive_GO_not_certified": ngbad,
            "S_star_median": round(statistics.median(ss), 3) if ss else None, "S_star_max": round(max(ss), 3) if ss else None}
out = {"all": blk(rows), "by_measure": {}, "by_pool": {}, "by_pool_measure": {}, "groups": {}}
for m in sorted({r["measure"] for r in rows}): out["by_measure"][m] = blk([r for r in rows if r["measure"] == m])
for b in sorted({r["benchmark"] for r in rows}):
    out["by_pool"][b] = blk([r for r in rows if r["benchmark"] == b])
    for m in sorted({r["measure"] for r in rows}): out["by_pool_measure"][f"{b}/{m}"] = blk([r for r in rows if r["benchmark"] == b and r["measure"] == m])
out["groups"]["multiple_choice"] = blk([r for r in rows if r["benchmark"] in MC]); out["groups"]["math_code"] = blk([r for r in rows if r["benchmark"] in MATHCODE])
out["lock_check_nonnull"] = sum(1 for r in rows if r["lock_check"])
out["distinct_pairs"] = len({(r["small"], r["big"]) for r in rows})
out["max_secs"] = max(r["secs"] for r in rows)
json.dump(out, open(sys.argv[2], "w"), indent=1, sort_keys=True)
for k in ("all",): print(k, out[k])
for k, v in out["by_measure"].items(): print(k, v)
for k, v in out["groups"].items(): print(k, v)
for k, v in out["by_pool"].items(): print(k, {x: v[x] for x in ("n", "GO", "NO-GO", "INCONCLUSIVE", "naive_GO", "naive_GO_not_certified")})
print("lock_check_nonnull", out["lock_check_nonnull"], "max_secs", out["max_secs"])
