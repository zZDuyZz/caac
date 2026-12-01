import json, sys, collections, hashlib
MAP, M4, FAM, OUT = sys.argv[1:5]
fam = json.load(open(FAM))['models']
rows = [json.loads(l) for l in open(MAP)]
def diff(e): return 'easy' if e < 0.10 else ('medium' if e < 0.30 else 'hard')
def key(r): return f"{r['pool']}|{r['small']}|{r['big']}|{r['measure']}"
info = {}
for r in rows:
    info[key(r)] = dict(
        lin='same' if fam[r['small']][0] == fam[r['big']][0] else 'different',
        ven='same' if fam[r['small']][1] == fam[r['big']][1] else 'different',
        diff=diff(r['big_only_error']), tier=r['tier'], verdict=r['verdict'],
        pair=(r['source'], r['small'], r['big']))
m4 = {}
for l in open(M4):
    j = json.loads(l); k = j['config']; assert k in info, k
    assert j['full_verdict'] == info[k]['verdict']
    sub = [x['sub']['verdict'] for x in j['runs'] if x['n_sub'] == 500]
    m4[k] = sub
def summ(keys):
    c = collections.Counter(info[k]['verdict'] for k in keys)
    pairs = {info[k]['pair'] for k in keys}
    mk = [k for k in keys if k in m4]
    goF = [v for k in mk if info[k]['verdict'] == 'GO' for v in m4[k]]
    wGO = sum(v == 'GO' for k in mk if info[k]['verdict'] == 'NO-GO' for v in m4[k])
    wNG = sum(v == 'NO-GO' for k in mk if info[k]['verdict'] == 'GO' for v in m4[k])
    nNG = sum(len(m4[k]) for k in mk if info[k]['verdict'] == 'NO-GO')
    return dict(configs=len(keys), pairs=len(pairs), GO=c['GO'], NOGO=c['NO-GO'], INC=c['INCONCLUSIVE'],
                primary=sum(info[k]['tier'] == 'primary' for k in keys), m4_configs=len(mk),
                m4_full_go_runs=len(goF), m4_go_given_full_go=(round(sum(v=='GO' for v in goF)/len(goF),3) if goF else None),
                m4_sub_go_full_nogo=wGO, m4_full_nogo_runs=nNG, m4_sub_nogo_full_go=wNG)
out = {'inputs': {p: hashlib.sha256(open(p,'rb').read()).hexdigest() for p in (MAP, M4, FAM)}}
allk = list(info)
for rule in ('lin', 'ven'):
    for f in ('same', 'different', None):
        for d in ('easy', 'medium', 'hard', None):
            ks = [k for k in allk if (f is None or info[k][rule] == f) and (d is None or info[k]['diff'] == d)]
            out[f"{rule}|{f or 'all'}|{d or 'all'}"] = summ(ks)
json.dump(out, open(OUT, 'w'), indent=1)
