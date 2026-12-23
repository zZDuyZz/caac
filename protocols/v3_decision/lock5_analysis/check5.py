"""After the opening: does the last-number rule fail right answers? Reads the text of every response graded wrong. Exploratory; the verdict of the lock is not changed."""
import pandas as pd,json,re,collections,random,sys
sys.path.insert(0,'/path/to/work/lock5');from parse5 import *
ws=lambda s:re.sub(r'\s+',' ',s).strip()
d=pd.read_pickle('/path/to/work/rb/routerbench/routerbench_0shot.pkl');g=d[d.eval_name=='grade-school-math']
Q={ws(json.loads(l)['question']):float(json.loads(l)['answer'].split('####')[-1].replace(',','').replace('$','')) for l in open('train.jsonl')}
def nums(s):
    o=[]
    for m in NUM.findall(s):
        try:o.append(float(m.replace('$','').replace(',','').rstrip('.')))
        except:pass
    return o
W=collections.Counter();ex=collections.defaultdict(list)
for r in g.to_dict('records'):
    q=ws(text(r['prompt']).split('Answer: 9')[-1]);G=Q[q]
    for m in('gpt-4-1106-preview','gpt-3.5-turbo-1106','claude-instant-v1'):
        t=re.split(r'\n\s*Question\s*:',text(r[m+'|model_response']))[0];a=answer(r[m+'|model_response']);ok=a is not None and abs(float(a)-G)<1e-6
        W[m,'n']+=1
        if ok:continue
        W[m,'wrong']+=1;sents=[s for s in re.split(r'(?<=[.!?])\s+|\n+',t.strip()) if s.strip()];last=sents[-1] if sents else ''
        inl=any(abs(x-G)<1e-6 for x in nums(last));anyw=any(abs(x-G)<1e-6 for x in nums(t));W[m,'gold in last sentence']+=inl;W[m,'gold anywhere']+=anyw
        ex[m,inl].append((G,a,t[-230:].replace('\n',' '),r[m]))
for k,v in W.items():print(k,v)
random.seed(1)
for inl in(True,False):
    print('=== GPT-4 graded wrong; gold in last sentence:',inl)
    for e in random.sample(ex['gpt-4-1106-preview',inl],12):print(e)
