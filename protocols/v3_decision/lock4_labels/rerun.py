import gzip,json,os,shutil,collections
F=json.load(open('/path/to/work/read4/flags.json'));C={c[0] for c in json.load(open('/path/to/work/read4/goldsuspect.json'))}
N={'qs':'Phi-4-mini-instruct','qb':'Phi-4'}
rows=[json.loads(l) for l in gzip.open('/path/to/work/ver/l4re_full/phi_gsm8k/rows.jsonl.gz','rt')]
key=collections.defaultdict(collections.Counter)
for r in rows:
    if r['correct']:key[r['qid']][r.get('answer_key')]+=1
def fl(ks):return {(N[m],q,j):g for k in ks for m in N for q,j,g,p in F[k][m]}
for name,ks,drop in(('A',['A'],0),('AB',['A','B'],0),('ABC',['A','B'],1)):
    f=fl(ks);d=f'/path/to/work/ver/l4re_{name}/phi_gsm8k';os.makedirs(d,exist_ok=True);n=0
    shutil.copy('/path/to/work/ver/l4re_full/phi_gsm8k/meta.json',d)
    with gzip.open(d+'/rows.jsonl.gz','wt') as o:
        for r in rows:
            r=dict(r);q=r['qid'];h=(r['model'],q,r['draw'])
            if h in f:
                assert not r['correct'];r['correct']=1 if not isinstance(r['correct'],bool) else True
                r['answer_key']=key[q].most_common(1)[0][0] if key[q] else f[h];n+=1
            if drop and q in C:continue
            o.write(json.dumps(r)+'\n')
    print(name,'changed',n)
