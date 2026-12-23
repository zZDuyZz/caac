import gzip,json,collections
B='/path/to/work/l4/lock4_out/gsm8k_train_%s.jsonl.gz'
for m in('qs','qb'):
    W=collections.Counter();A=collections.Counter();n=0;fin=collections.Counter();nw=0;ex={}
    for l in gzip.open(B%m,'rt'):
        r=json.loads(l)
        for j,g in enumerate([r['greedy']]+r['samples']):
            n+=1;fin[g['finish_reason']]+=1
            a=g.get('answer_raw');k=(r['gold'],str(a),str(g['answer']))
            if g['correct']:
                if str(a).strip()!=r['gold']:A[k]+=1
            else:W[k]+=1;nw+=1
            ex.setdefault(k,(r['query_id'],j))
    def num(s):
        try:return float(s.replace(',','').replace('$','').replace('\\',''))
        except:return None
    odd=[(k,c) for k,c in W.items() if num(k[1]) is None]
    near=[(k,c) for k,c in W.items() if num(k[1]) is not None and num(k[0]) is not None and abs(num(k[1])-num(k[0]))<=max(0.01*abs(num(k[0])),0.51)]
    print(m,'gens',n,'wrong',nw,'distinct wrong',len(W),'nonplain',len(odd),'near',len(near),'accepted-differing',len(A),sum(A.values()),fin)
    json.dump({'odd':[(k,c,ex[k]) for k,c in odd],'near':[(k,c,ex[k]) for k,c in near],'acc':[(k,c,ex[k]) for k,c in A.items()]},open(m+'.json','w'))
