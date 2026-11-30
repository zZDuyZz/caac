"""Descriptive add-on (NOT in DECISION_lc): the n=2000 column covers only the 209 configurations with >= 2000
questions, so the pooled curve mixes populations. Here every n is restricted to those 209 configurations.
Usage: python lc_like_for_like.py LC_RUNS M4_RUNS OUT_JSON"""
import json, sys, collections
lc_p, m4_p, out_p = sys.argv[1:4]
lc = {json.loads(l)['config']: json.loads(l) for l in open(lc_p, encoding='utf-8')}
m4 = {json.loads(l)['config']: json.loads(l) for l in open(m4_p, encoding='utf-8')}
keep = [c for c, r in lc.items() if 2000 not in r['skipped_sizes']]
cnt = collections.defaultdict(lambda: collections.Counter())
for c in keep:
    full = lc[c]['full_verdict']
    for x in lc[c]['runs']:
        cnt[(full, x['n'])][x['sub']['verdict']] += 1
    for x in m4[c]['runs']:
        cnt[(full, x['n_sub'])][x['sub']['verdict']] += 1
out = {'n_configs': len(keep), 'by_full': {}}
for full in ['GO', 'NO-GO', 'INCONCLUSIVE']:
    nc = sum(1 for c in keep if lc[c]['full_verdict'] == full)
    row = {'configs': nc}
    for n in [100, 250, 500, 1000, 2000]:
        k = cnt[(full, n)]; t = sum(k.values())
        row[str(n)] = {v: round(k[v] / t, 4) for v in ['GO', 'NO-GO', 'INCONCLUSIVE']} | {'runs': t}
    out['by_full'][full] = row
json.dump(out, open(out_p, 'w'), indent=1)
for f, r in out['by_full'].items():
    print(f, r['configs'], ' '.join(f"{n}:{r[str(n)]['GO']:.3f}/{r[str(n)]['NO-GO']:.3f}" for n in [100, 250, 500, 1000, 2000]))
