"""For every GO of the relative map (map_v3_rel/map.jsonl), is the cheaper model alone (policy k1_tau1_cutnone_escalate: serve its single answer, never escalate)
more accurate than the large one (delta_hat < 0)? Reads the per-configuration reports; writes small_alone.json. Usage: python small_alone.py MAP.jsonl REPORT_DIR [REPORT_DIR2] OUT.json"""
import json, os, sys
mp, *dirs, out = sys.argv[1:]
res = []
for l in open(mp):
    r = json.loads(l)
    if r['verdict'] != 'GO': continue
    f = next(os.path.join(d, r['report']) for d in dirs if os.path.exists(os.path.join(d, r['report'])))
    p = {q['policy']: q for q in json.load(open(f))['R2_estimates']['all_policies']}['k1_tau1_cutnone_escalate']
    res.append({'report': r['report'], 'tier': r['tier'], 'small_alone_delta_hat': p['delta_hat']})
json.dump(res, open(out, 'w'), indent=0)
print(len(res))
