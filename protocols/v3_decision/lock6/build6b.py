"""build6.py with Deviation L6-1 (one changed line, see DEVIATION_L6_1.md). Lock 6 pool: MMLU-Pro without math, three cheap models that vote and GPT-4o.
Usage: python build6.py ZIP_DIR OUT_DIR --dry | --open [VARIANT]
VARIANT (default main; the verdict of the lock is that of main): big_lenient, official, prefix2000, all12k. See PREREGISTRATION_LOCK6.md, "Secondary analyses".
ZIP_DIR holds the four files eval_results/model_outputs_*_5shots.zip of github.com/TIGER-AI-Lab/MMLU-Pro at commit f418b11 (sha256 in HASHES.txt).
--dry writes SYNTHETIC labels and never uses a reference answer. --open uses the field `answer`; run it only after the tag lock6-freeze is public.
The files' own field `pred` is never used."""
import sys,json,re,random,hashlib,zipfile
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,'src')
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT,VERSION,Row
CHEAP=['gemini-1.5-flash-002','gpt-4o-mini','deepseek-chat-v2_5'];BIG='gpt-4o-2024-08-06'
PRICE={'gemini-1.5-flash-002':(.075,.30),'gpt-4o-mini':(.15,.60),'deepseek-chat-v2_5':(.14,.28),BIG:(2.5,10.)}   # USD per million input / output tokens
CAPS={'cheap-trio':600_000,BIG:6_000_000}   # hard caps in 1e-8 USD: 0.006 USD for the three cheap calls together, 0.06 for one GPT-4o call
PAT=re.compile(r'answer is:?\s*\**\s*\\?\(?\s*([A-J])\b')
def answer(t):
    """the LAST 'answer is (X)' of the response (the target question comes last in the 5-shot prompt); None if there is none"""
    m=PAT.findall(t or '');return m[-1] if m else None
def official(t):
    """extraction of the benchmark's own compute_accuracy.py, level 2, without its random guess"""
    t=t or ''
    for p,f in((r"answer is \(?([A-J])\)?",0),(r".*[aA]nswer:\s*([A-J])",0),(r"\b([A-J])\b(?!.*\b[A-J]\b)",re.DOTALL)):
        m=re.search(p,t,f)
        if m:return m.group(1)
    return None
ws=lambda s:re.sub(r'\s+',' ',s).strip().lower()
def load(zdir):
    B={}
    for m in CHEAP+[BIG]:
        z=zipfile.ZipFile(Path(zdir)/f'model_outputs_{m}_5shots.zip');n=[x for x in z.namelist() if x.endswith('.json') and not x.startswith('__')][0]
        B[m]={r['question_id']:r for r in json.load(z.open(n))}
    return B
def select(B,math=False,dedupe=True):
    """question ids present with the same text and options in all four files; no math; one question per shared opening of 120 characters (lowest id)"""
    out=[];seen=set();drop=Counter()
    for i in sorted(set().union(*B.values())):
        if any(i not in b for b in B.values()):drop['missing in a file']+=1;continue
        R=[b[i] for b in B.values()]
        if len({ws(r['question']) for r in R})>1 or len({json.dumps(r['options']) for r in R})>1:drop['text differs']+=1;continue
        if not math and R[0]['category']=='math':drop['math']+=1;continue
        k=ws(R[0]['question'])[:120]
        if dedupe and k in seen:drop['shared opening']+=1;continue
        seen.add(k);out.append(i)
    return out,dict(drop)
def cost(m,r,extra=0):
    """estimated USD: characters/4 as tokens; question and options in, response out; extra = tokens of a shared prompt prefix"""
    i=(len(r['question'])+sum(map(len,r['options'])))/4+extra;o=len(r['model_outputs'] or '')/4
    return (i*PRICE[m][0]+o*PRICE[m][1])/1e6
def main(zdir,out,mode,variant='main',seed=6):
    assert mode in('--dry','--open') and variant in('main','big_lenient','official','prefix2000','all12k');B=load(zdir)
    ids,drop=select(B,math=variant=='all12k',dedupe=variant!='all12k');get=official if variant=='official' else answer;extra=2000 if variant=='prefix2000' else 0;rng=random.Random(seed);rows=[]
    for i in ids:
        A={m:get(B[m][i]['model_outputs']) for m in B}
        if mode=='--open':
            G={B[m][i]['answer'] for m in B if m!='gpt-4o-mini'};assert len(G)==1,i;g=G.pop()   # Deviation L6-1: the July 2024 file holds an older reference for 6 questions
        else:g=(A[BIG] if rng.random()<.72 else rng.choice([A[m] for m in CHEAP]+['A'])) or 'A'
        for name,ms in(('cheap-trio',CHEAP),(BIG,[BIG])):
            for d,m in enumerate(ms):
                c=cost(m,B[m][i],extra);ok=A[m]==g or (variant=='big_lenient' and m==BIG and A[m] is None);rows.append(Row(qid=f'mmp_{i}',model=name,draw=d,correct=ok,answer_key=A[m],cost_usd=c,out_tokens=int(round(c*1e8)),in_tokens=0))
    rows.sort(key=lambda r:(r.model,r.qid,r.draw));part=defaultdict(int)
    for r in rows:part[(r.model,r.qid)]+=r.out_tokens
    assert all(v<=CAPS[m] for (m,_),v in part.items())
    d=Path(out)/('mmp_mmlupro' if variant=='main' else 'mmp_'+variant.replace('_',''));d.mkdir(parents=True,exist_ok=True);write_rows(rows,d/'rows.jsonl.gz')
    meta={"format":FORMAT,"version":VERSION,"source":{"name":"MMLU-Pro official model outputs, regraded","url":"https://github.com/TIGER-AI-Lab/MMLU-Pro","version_or_sha":"f418b116db00b065"},
    "grader":{"kind":"exact","name":"last 'answer is (X)' equals the reference letter"},"answer_equivalence":"exact","answer_keys":True,"caps":CAPS,
    "notes":f"Lock 6 {mode[2:]}, variant {variant}; cheap-trio draws 0,1,2 = {', '.join(CHEAP)}; out_tokens = round(cost_usd*1e8)","adapter":{"name":"lock6.build6","draw0":CHEAP[0]}}
    (d/'meta.json').write_text(json.dumps(meta,indent=2,sort_keys=True)+'\n');print(json.dumps({'mode':mode,'variant':variant,'questions':len(ids),'dropped':drop,'rows':len(rows)}))
if __name__=='__main__':main(*sys.argv[1:5])
