import sys,json,hashlib,numpy as np,pandas as pd
sys.path.insert(0,'/path/to/work/gh/caac/src')
from caac.pool_v1.audit import audit3,AuditInput,PolicyData
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
d=pd.read_pickle(sys.argv[1])
M=[c for c in d.columns if '|' not in c and c not in('sample_id','prompt','eval_name','oracle_model_to_route_to')]
b=lambda n:'mmlu' if n.startswith('mmlu-') else {'hellaswag':'hellaswag','arc-challenge':'arc','winogrande':'winogrande','mbpp':'mbpp'}.get(n)
d['b']=d.eval_name.map(b);mc={m:d[m+'|total_cost'].mean() for m in M}   # pair order: mean cost over the full file, as N4a
d=d.dropna(subset=['b']).drop_duplicates('sample_id').reset_index(drop=True)
d['tr']=[int(hashlib.sha256(('caac-n4b-v1|'+s).encode()).hexdigest(),16)%2==0 for s in d.sample_id]
order=sorted(M,key=lambda m:mc[m]);eps,s,de=.02,.20,.10;out=[]
for W in('mixed','mmlu','hellaswag'):
    g=d if W=='mixed' else d[d.b==W]
    A,T=g[g.tr],g[~g.tr];txt=lambda x:[str(p) for p in x.prompt]
    v=TfidfVectorizer(ngram_range=(1,2),min_df=3,max_features=50000,sublinear_tf=True);XA=v.fit_transform(txt(A));XT=v.transform(txt(T))
    oof={};pt={}
    for m in M:
        y=(A[m]==1).values.astype(int);p=np.zeros(len(y))
        for i,j in KFold(5,shuffle=True,random_state=0).split(XA):
            p[j]=LogisticRegression(C=1,max_iter=300).fit(XA[i],y[i]).predict_proba(XA[j])[:,1]
        oof[m]=p;pt[m]=LogisticRegression(C=1,max_iter=300).fit(XA,y).predict_proba(XT)[:,1]
    q=list(T.sample_id);n=len(q);print(W,'train',len(A),'audit',n,flush=True)
    for i,S in enumerate(order):
        for B in order[i+1:]:
            es=(T[S]!=1).values;eb=(T[B]!=1).values;cs=T[S+'|total_cost'].values.astype(float);cb=T[B+'|total_cost'].values.astype(float)
            so=oof[S]-oof[B];st=pt[S]-pt[B];P=[]
            for sh in range(1,11):
                sv=np.ones(n,bool) if sh==10 else st>=np.quantile(so,1-sh/10)
                P.append((sh,sv,np.where(sv,es,eb),np.where(sv,cs,cb),np.where(sv,cs,0.)))
            inp=AuditInput(qids=q,big_cost=cb.tolist(),policies=[PolicyData(f'share{h}',[True]*n,e.astype(int).tolist(),c.tolist(),small_part=a.tolist()) for h,_,e,c,a in P],c_max=float(cs.max()+cb.max()),big_error=eb.astype(int).tolist(),small_max=float(cs.max()),big_max=float(cb.max()))
            r=audit3(inp,claim='relative',eps=eps,s=s,delta=de,rel_mode='fixed_n')
            pe=[(float(e.mean()-eb.mean()),float(1-c.sum()/cb.sum()),float(sv.mean())) for _,sv,e,c,_ in P]
            rec=dict(W=W,small=S.split('/')[-1],big=B.split('/')[-1],n=n,verdict=r.verdict,chosen=r.chosen,passing=r.go.get('policies_passing'),naive=any(a<=eps and b>=s for a,b,_ in pe),small_err=float(es.mean()),big_err=float(eb.mean()),pol=pe)
            out.append(rec)
    json.dump(out,open('n4b_rows.json','w'))
    k=[r for r in out if r['W']==W];print(W,{v:sum(r['verdict']==v for r in k) for v in('GO','INCONCLUSIVE','NO-GO')},'naive',sum(r['naive'] for r in k),flush=True)
    for r in k:
        if r['verdict']=='GO' and r['pol'][9][0]>eps:print('  router GO',r['small'],r['big'],r['chosen'],[round(x,3) for x in r['pol'][int(r['chosen'][5:])-1]],'alone',round(r['pol'][9][0],3),r['passing'],flush=True)
