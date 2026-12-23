"""Usage: python analyze7_pilot.py OUT_DIR N_CONFIRM > summary
Point estimates for every pair and policy on the pilot questions, and the rough chance that the locked audit would say GO on N_CONFIRM
fresh questions (normal approximation; the audit itself is not run here). Used only to choose the pair and the policies of Lock 7."""
import json, math, sys
from collections import Counter
from pathlib import Path
from statistics import NormalDist
import common7 as c

out, N = Path(sys.argv[1]), int(sys.argv[2]); Z = NormalDist()
gold = json.load(open(out / "gold.json")); EPS, S, DELTA = 0.02, 0.20, 0.10
POL = [(1, 1), (2, 2), (4, 2), (4, 3), (4, 4)]           # k draws, votes needed: vote shares 0.5, 0.75 and 1
R = {}
for t, (_, _, draws) in c.MODELS.items():
    d = [{r["id"]: r for r in c.read_jsonl(out / f"{t}.draw{i}.jsonl")} for i in range(draws)]
    if all(len(x) == len(gold) for x in d):
        R[t] = d
    elif any(d):
        print(f"{t}: incomplete {[len(x) for x in d]} of {len(gold)}, left out")
T = {}
for r in c.read_jsonl(out / "timing.jsonl"):
    a = T.setdefault(r["tag"], [0, 0.0])
    if r["draw"] == 0:
        a[0] += r["tokens"]; a[1] += r["seconds"]
key = lambda r: c.answer(r["text"], r["finish"])
print("model        right%  no letter%  cut%  mean tokens  tokens/s (greedy pass)")
for t, d in R.items():
    x = list(d[0].values()); n = len(x)
    print(f"{t:10s} {100*sum(key(r)==gold[str(r['id'])][0] for r in x)/n:8.1f} {100*sum(key(r) is None for r in x)/n:9.1f} "
          f"{100*sum(r['finish']=='length' for r in x)/n:7.1f} {sum(r['out'] for r in x)/n:10.0f} {T[t][0]/max(T[t][1],1e-9) if t in T else 0:12.0f}")
res = []
for s, b in c.PAIRS:
    if s not in R or b not in R:
        continue
    lam = c.MODELS[b][1] / c.MODELS[s][1]
    lt = (T[s][0] / T[s][1]) / (T[b][0] / T[b][1]) if s in T and b in T and T[s][1] and T[b][1] else float("nan")
    print(f"\n{c.MODELS[s][0]} -> {c.MODELS[b][0]}: cost ratio per token {lam:.2f} by parameters, {lt:.2f} by measured time")
    print("policy   served%  excess pts   s.e.  saving (params)  saving (time)  saving (raw tokens)  chance of GO")
    ids = list(R[b][0]); n = len(ids); Bt = sum(R[b][0][i]["out"] for i in ids)
    for k, need in POL:
        diff, sv, cs, cb, per = [], 0, 0, 0, []
        for i in ids:
            g = gold[str(i)][0]; dr = [R[s][j][i] for j in range(k)]; ks = [key(r) for r in dr]
            u = sum(r["out"] for r in dr); cs += u; V = Counter(x for x in ks if x)
            top = max(V.values()) if V else 0; bg = key(R[b][0][i]) == g; e = 0
            if top >= need:
                a = next(x for x in ks if x and V[x] == top); sv += 1; diff.append(int(a != g) - int(not bg))
            else:
                e = R[b][0][i]["out"]; cb += e; diff.append(0)
            per.append((1 - S) * R[b][0][i]["out"] - e - u / lam)      # > 0 on average when the saving is above S
        m = sum(diff) / n; sd = math.sqrt(sum((x - m) ** 2 for x in diff) / (n - 1)); q = sum(per) / n
        sq = math.sqrt(sum((x - q) ** 2 for x in per) / (n - 1)); z = Z.inv_cdf(1 - DELTA / len(POL)); h = N / 2
        p = Z.cdf((EPS - m) / (max(sd, 1e-9) / math.sqrt(h)) - z) * Z.cdf(q / (max(sq, 1e-9) / math.sqrt(h)) - z)
        save = lambda l: 1 - (cs / l + cb) / Bt
        res.append({"pair": [s, b], "k": k, "need": need, "served": sv / n, "excess": m, "se": sd / math.sqrt(n), "saving_params": save(lam),
                    "saving_time": save(lt), "saving_raw": save(1), "chance_go": p, "wrong_only_policy": diff.count(1), "wrong_only_big": diff.count(-1)})
        print(f"{need} of {k}  {100*sv/n:8.1f} {100*m:10.2f} {100*sd/math.sqrt(n):7.2f} {save(lam):14.2f} {save(lt):15.2f} {save(1):17.2f} {p:16.2f}")
json.dump(res, open(out / "pilot_summary.json", "w"), indent=1)
