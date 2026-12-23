"""Exploratory regrading of the Lock 5 pool (after the opening). Votes unchanged; only `correct` changes, by the same rule for all models."""
import pandas as pd,json,re,sys,gzip,hashlib,shutil,os,numpy as np
sys.path.insert(0,'/path/to/work/lock5');from parse5 import *
ws=lambda s:re.sub(r'\s+',' ',s).strip()
d=pd.read_pickle('/path/to/work/rb/routerbench/routerbench_0shot.pkl');g=d[d.eval_name=='grade-school-math']
Q={ws(json.loads(l)['question']):float(json.loads(l)['answer'].split('####')[-1].replace(',','').replace('$','')) for l in open('/path/to/work/lock5/train.jsonl')}
def nums(s):
    o=[]
    for m in NUM.findall(s):
        try:o.append(float(m.replace('$','').replace(',','').rstrip('.')))
        except:pass
    return o
MM={('cheap-duo',0):'gpt-3.5-turbo-1106',('cheap-duo',1):'claude-instant-v1',('gpt-4-1106-preview',0):'gpt-4-1106-preview'}
T={}
for r in g.to_dict('records'):
    q=ws(text(r['prompt']).split('Answer: 9')[-1]);G=Q[q];i='rbgsm_'+hashlib.sha256(q.encode()).hexdigest()[:16]
    for m in set(MM.values()):
        t=re.split(r'\n\s*Question\s*:',text(r[m+'|model_response']))[0].strip();s=[x for x in re.split(r'(?<=[.!?])\s+|\n+',t) if x.strip()];eq=lambda z:any(abs(x-G)<1e-6 for x in z)
        a=answer(r[m+'|model_response']);l=a is not None and abs(float(a)-G)<1e-6
        T[i,m]=dict(sent=l or eq(nums(s[-1] if s else '')),src=r[m]>=.75,anyw=eq(nums(t)))
rows=[json.loads(l) for l in gzip.open('/path/to/work/lock5/open/rbg_gsm8k/rows.jsonl.gz','rt')]
for k in('sent','src','anyw'):
    p=f'/path/to/work/lock5/re_{k}/rbg_gsm8k';os.makedirs(p,exist_ok=True);shutil.copy('/path/to/work/lock5/open/rbg_gsm8k/meta.json',p)
    with gzip.open(p+'/rows.jsonl.gz','wt') as f:
        for r in rows:f.write(json.dumps({**r,'correct':bool(T[r['qid'],MM[r['model'],r['draw']]][k])})+'\n')
    A={(r['qid'],r['model'],r['draw']):r for r in rows};qs=sorted({r['qid'] for r in rows})
    ag=np.array([A[q,'cheap-duo',0].get('answer_key') is not None and A[q,'cheap-duo',0].get('answer_key')==A[q,'cheap-duo',1].get('answer_key') for q in qs]);e=lambda m:np.array([not T[q,m][k] for q in qs])
    b,s=e('gpt-4-1106-preview'),e('gpt-3.5-turbo-1106');D=np.where(ag,s*1-b*1,0);print(k,'gpt4 err',b.mean().round(4),'gpt3.5',s.mean().round(4),'instant',e('claude-instant-v1').mean().round(4),'cascade err',np.where(ag,s,b).mean().round(4),'excess',D.mean().round(4),'theta',(D!=0).mean().round(4),'served',ag.mean().round(3))
import sys as _s;_s.path.insert(0,'/path/to/work/gh/caac/src')
from caac.pool_v1.audit import rel_quality_go_p,_order
o=_order(qs,'caac-audit-v1');k='sent'
last={(r['qid'],r['model'],r['draw']):r['correct'] for r in rows}
S=np.array([T[q,'gpt-3.5-turbo-1106']['sent'] for q in qs]);SL=np.array([last[q,'cheap-duo',0] for q in qs]);BS=np.array([T[q,'gpt-4-1106-preview']['sent'] for q in qs]);BA=np.array([T[q,'gpt-4-1106-preview']['anyw'] for q in qs])
def rep(n,s,b):
    D=np.where(ag,(~s).astype(int)-(~b).astype(int),0);print(n,'excess',D.mean().round(4),'harm',(D>0).sum(),'help',(D<0).sum(),'p',rel_quality_go_p(D.tolist(),.02,o,.025,'fixed_n'))
rep('sentence rule',S,BS);rep('small: last number only; large: sentence',SL,BS);rep('worst: small last number, large gold anywhere',SL,BA)
print('served & small right only by sentence rule',(ag&S&~SL).sum())
tx={}
for r in g.to_dict('records'):
    q=ws(text(r['prompt']).split('Answer: 9')[-1]);tx['rbgsm_'+hashlib.sha256(q.encode()).hexdigest()[:16]]=(q,Q[q],text(r['gpt-3.5-turbo-1106|model_response']),text(r['gpt-4-1106-preview|model_response']))
json.dump([dict(qid=qs[i],q=tx[qs[i]][0],gold=tx[qs[i]][1],small=tx[qs[i]][2][-260:],big=tx[qs[i]][3][-260:],kind=kk) for i in range(len(qs)) for kk,c in(('help',ag[i] and S[i] and not BS[i]),('harm',ag[i] and not S[i] and BS[i]),('sent_only',ag[i] and S[i] and not SL[i])) if c],open('decisive.json','w'),indent=1)
dec=json.load(open('decisive.json'));so=[x for x in dec if x['kind']=='sent_only'];h=[x for x in dec if x['kind']=='help']
bad={so[37]['qid'],so[52]['qid']};good={x['qid'] for x in h if x['gold'] in(2.0,36.0) and ('two $10' in x['big'] or '3600 centi' in x['big']) or (x['gold']==9.0 and '9 a.m.' in x['big'])}
print(len(bad),len(good));S2=np.array([S[i] and qs[i] not in bad for i in range(len(qs))]);B2=np.array([BS[i] or qs[i] in good for i in range(len(qs))]);rep('after reading',S2,B2)
D=np.where(ag,(~S2).astype(int)-(~B2).astype(int),0);R5=dict(n=len(qs),served=float(ag.mean()),registered=dict(cascade=1034,big=1162),gpt4_failed_right=int((BS&~np.array([last[q,'gpt-4-1106-preview',0] for q in qs])).sum()),sentence=dict(cascade=int(np.where(ag,~S,~BS).sum()),big=int((~BS).sum()),excess=float(np.where(ag,(~S).astype(int)-(~BS).astype(int),0).mean())),read=dict(cascade=int(np.where(ag,~S2,~B2).sum()),big=int((~B2).sum()),excess=float(D.mean()),p=rel_quality_go_p(D.tolist(),.02,o,.025,'fixed_n')),sent_only=len(so),harm=int((D>0).sum()),help=int((D<0).sum()))
json.dump(R5,open('lock5_summary.json','w'),indent=1);print(R5)
