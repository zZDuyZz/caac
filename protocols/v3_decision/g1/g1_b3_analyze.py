"""B3 as declared in DECISION_g1_before_run.md rev.1 (33e24575): share of GO / NO-GO / INCONCLUSIVE per configuration
over B = 200 subject resamples, against the full-pool verdict."""
import json, sys, hashlib, collections
B12, B3, OUT = sys.argv[1:4]
full = {r["config"]: r["verdict"] for r in json.load(open(B12))}
rows = [json.loads(l) for l in open(B3)]
by = collections.defaultdict(list)
for r in rows:
    by[r["config"]].append(r)
assert set(by) == set(full) and all(len(v) == 200 and sorted(x["b"] for x in v) == list(range(200)) for v in by.values())
per = {}
for c, v in sorted(by.items()):
    k = collections.Counter(x["verdict"] for x in v)
    per[c] = {"full": full[c], "GO": k["GO"] / 200, "NO-GO": k["NO-GO"] / 200, "INCONCLUSIVE": k["INCONCLUSIVE"] / 200,
              "same_as_full": k[full[c]] / 200, "opposite": (k["NO-GO"] if full[c] == "GO" else k["GO"] if full[c] == "NO-GO" else 0) / 200,
              "chosen_same": (sum(x["chosen"] == collections.Counter(y["chosen"] for y in v if y["verdict"] == "GO").most_common(1)[0][0]
                                 for x in v if x["verdict"] == "GO") / max(1, k["GO"])) if k["GO"] else None}
grp = collections.defaultdict(list)
for c, p in per.items():
    grp[p["full"]].append(p)
summ = {f: {"configs": len(ps), "mean_same": round(sum(p["same_as_full"] for p in ps) / len(ps), 3),
            "min_same": min(p["same_as_full"] for p in ps), "max_opposite": max(p["opposite"] for p in ps),
            "mean_opposite": round(sum(p["opposite"] for p in ps) / len(ps), 4)} for f, ps in grp.items()}
out = {"inputs": {p: hashlib.sha256(open(p, "rb").read()).hexdigest() for p in (B12, B3)}, "per_config": per, "by_full_verdict": summ}
json.dump(out, open(OUT, "w"), indent=1, sort_keys=True)
print(json.dumps(summ, indent=1))
for c, p in per.items():
    print(f"{p['full']:13s} GO {p['GO']:.3f} NOGO {p['NO-GO']:.3f} INC {p['INCONCLUSIVE']:.3f}  {c.split('|',1)[1]}")
