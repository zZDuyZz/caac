"""Second step of the RouterBench adapter (run after build_rb.py): store cost in units of 1e-8 USD as out_tokens
(in_tokens 0), set caps to the largest encoded cost per model, so the official usd bound equals the largest observed cost.
Also writes the lock copy: audit_lock_v3.json + source rb (usd only) + pairs = all (cheaper, dearer) by mean cost over the file."""
import json, copy, sys
import pandas as pd
from pathlib import Path
sys.path.insert(0, 'src')
from caac.pool_v1.io import load_pool_v1, write_rows
POOLS = Path(sys.argv[1]); PKL = sys.argv[2]; LOCK_IN = sys.argv[3]; LOCK_OUT = sys.argv[4]
d = pd.read_pickle(PKL)
mods = [c for c in d.columns if '|' not in c and c not in ('sample_id', 'prompt', 'eval_name', 'oracle_model_to_route_to')]
mc = {m.split('/')[-1]: float(d[m + '|total_cost'].mean()) for m in mods}
order = sorted(mc, key=mc.get)
for p in sorted(POOLS.iterdir()):
    rows, rerr, meta, merr = load_pool_v1(p); assert not rerr
    caps = {}
    for r in rows:
        r.out_tokens = int(round(r.cost_usd * 1e8)); r.in_tokens = 0
        caps[r.model] = max(caps.get(r.model, 0), r.out_tokens)
    write_rows(rows, p / 'rows.jsonl.gz')
    m = json.loads((p / 'meta.json').read_text()); m['caps'] = caps
    m['notes'] += "; out_tokens = round(cost_usd*1e8) (cost in 1e-8 USD units, in_tokens 0), so the official usd bound equals the largest observed cost"
    (p / 'meta.json').write_text(json.dumps(m, indent=2, sort_keys=True) + "\n")
L = json.load(open(LOCK_IN)); L2 = copy.deepcopy(L)
L2['cost']['measures']['rb'] = ['usd']
L2['pairs']['primary']['rb'] = [[a, b] for i, a in enumerate(order) for b in order[i + 1:]]
L2['status'] = 'draft'
L2['note'] += " | N4 copy: adds source rb (RouterBench 0-shot), usd only, pairs = all (cheaper, dearer) by mean cost over the full file; nothing else changed."
json.dump(L2, open(LOCK_OUT, 'w'), indent=1)
