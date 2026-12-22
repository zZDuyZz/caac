import json,collections
R=json.load(open('n4b_rows.json'));print(len(R));S={}
for W in('mixed','mmlu','hellaswag'):
    k=[r for r in R if r['W']==W];go=[r for r in k if r['verdict']=='GO'];rt=[r for r in go if r['pol'][9][0]>.02]
    S[W]=dict(n=k[0]['n'],GO=len(go),INC=sum(r['verdict']=='INCONCLUSIVE' for r in k),NOGO=sum(r['verdict']=='NO-GO' for r in k),naive=sum(r['naive'] for r in k),naive_not_go=sum(r['naive'] and r['verdict']!='GO' for r in k),go_not_naive=sum((not r['naive']) and r['verdict']=='GO' for r in k),router=len(rt),alone_better=sum(r['pol'][9][0]<=0 for r in go),
      router_rows=[dict(small=r['small'],big=r['big'],alone=round(100*r['pol'][9][0],1),share=round(100*r['pol'][int(r['chosen'][5:])-1][2]),exc=round(100*r['pol'][int(r['chosen'][5:])-1][0],1),sav=round(100*r['pol'][int(r['chosen'][5:])-1][1]),rand=round(100*r['pol'][int(r['chosen'][5:])-1][2]*r['pol'][9][0],1)) for r in rt])
S['total']={k:sum(S[w][k] for w in('mixed','mmlu','hellaswag')) for k in('GO','INC','NOGO','naive','naive_not_go','go_not_naive','router','alone_better')}
S['total']['rand_breaks']=sum(x['rand']>2 for w in('mixed','mmlu','hellaswag') for x in S[w]['router_rows'])
json.dump(S,open('n4b_summary.json','w'),indent=1)
for w in S:
    print(w,{k:v for k,v in S[w].items() if k!='router_rows'})
    for x in S[w].get('router_rows',[]):print('  ',x)
