"""Lock 4 label reading: list of generations whose final value equals the gold but was graded wrong (A),
and answers that give the right parts without the requested total (B). Then questions where both models agree on one non-gold answer (C)."""
import gzip,json,re,collections
B='/path/to/work/l4/lock4_out/gsm8k_train_%s.jsonl.gz'
def plain(s):
    s=str(s).replace('{,}',',')
    s=re.sub(r'\\text\s*\{([^}]*)\}',r' \1 ',s);s=re.sub(r'\\[ ,;:!]',' ',s).replace('\\','')
    return re.sub(r'\s+',' ',s).strip()
unit=re.compile(r'^[$€]?\s*([\d,]+(?:\.\d+)?)\s*(dollars|pills|days|MB|weeks|weeks?|square feet|ft\^2|miles per gallon|°|/week|%\)?)?\.?$')
A=collections.defaultdict(list);Bp=collections.defaultdict(list)
special={('gsm8k_train_700','300 cents'),('gsm8k_train_2680','120 months'),('gsm8k_train_6610','4 dozen'),('gsm8k_train_7270','3.67 minutes'),
('gsm8k_train_3574','72 assured nuts total final reflecting correct'),}
parts={'gsm8k_train_436','gsm8k_train_883','gsm8k_train_4776'}
for m in('qs','qb'):
    for l in gzip.open(B%m,'rt'):
        r=json.loads(l);q=r['query_id'];g=float(r['gold'])
        for j,x in enumerate([r['greedy']]+r['samples']):
            if x['correct']:continue
            p=plain(x.get('answer_raw'));u=unit.match(p);ok=False
            if u and float(u.group(1).replace(',',''))==g:ok=True
            if (q,p) in special or (q=='gsm8k_train_3967' and p.startswith('9 and primary')):ok=True
            if re.match(r'^192 ?million',p):ok=g==192e6
            if re.match(r'^(7|10):00 ?(pm|PM)?$',p) and int(p.split(':')[0])==g:ok=True
            if ok:A[m].append((q,j,r['gold'],p))
            elif q in parts:
                n=sorted(int(v) for v in re.findall(r'\d+',p))
                if n in([4,18],[39,74],[600,1000,1200]):Bp[m].append((q,j,r['gold'],p))
for m in A:
    print(m,'A',len(A[m]),'questions',len({a[0] for a in A[m]}),'B',len(Bp[m]))
    print(collections.Counter((a[0],a[2],a[3]) for a in A[m]))
json.dump({'A':A,'B':Bp},open('flags.json','w'),indent=1)
# C
recs={m:{json.loads(l)['query_id']:json.loads(l) for l in gzip.open(B%m,'rt')} for m in('qs','qb')}
C=[]
for q,rb in recs['qb'].items():
    def top(r):
        c=collections.Counter(str(x['answer']) for x in [r['greedy']]+r['samples'] if x.get('answer') is not None);return c.most_common(1)[0] if c else (None,0)
    tb,ts=top(rb),top(recs['qs'][q])
    wrongb=sum(not x['correct'] for x in [rb['greedy']]+rb['samples'])
    if wrongb>=8 and tb[1]>=8 and tb[0]==ts[0] and ts[1]>=5:C.append((q,rb['gold'],tb,ts))
print('C',len(C),C);json.dump(C,open('goldsuspect.json','w'))
