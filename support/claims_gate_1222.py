import json,hashlib,os,gzip,math,collections
C=json.load(open('claims_main_new.json'));t=open('caac_paper/main.tex').read()
allp=[os.path.join(dp,x) for r in('/home/claude','/tmp','/home/claude/gh') for dp,dn,fn in os.walk(r) if '/.git' not in dp and 'tool-results' not in dp for x in fn]
allp=sorted(set(allp));by=collections.defaultdict(list)
for p in allp:by[os.path.basename(p)].append(p)
sha=lambda p:hashlib.sha256(open(p,'rb').read()).hexdigest()
memo={}
def load(p):
    if p in memo:return memo[p]
    s=(gzip.open(p,'rt') if p.endswith('.gz') else open(p)).read();q=p[:-3] if p.endswith('.gz') else p
    if q.endswith('.jsonl'):d=[json.loads(l) for l in s.splitlines() if l.strip()]
    else:
        try:d=json.loads(s)
        except Exception:d=s
    memo[p]=d;return d
def ev(c,p):
    G={'d':load(p),'json':json,'math':math,'collections':collections}
    v=eval(c['expr'],G)
    out={str(v)}
    try:out.add(c.get('fmt','{}').format(v))
    except Exception:pass
    return str(c['expect']) in out,v
import glob
G='/home/claude/gh/caac/protocols/v3_decision/'
EX=[p for p in allp if p.startswith(G) and ('/s5/' in p or '/m4/results' in p or '/baselines/results' in p or '/relative_rounds/' in p or '/confirm_b/' in p or '/ua/' in p or '/qwen/' in p) and p.endswith(('.json','.jsonl','.jsonl.gz')) and '/reports/' not in p and '/pools/' not in p]
ALIAS={'sb1/map.jsonl':glob.glob('/home/claude/plat4/out*/map.jsonl')+glob.glob('/home/claude/work/**/map*.jsonl',recursive=True)+glob.glob('/home/claude/plat4/**/map*.jsonl',recursive=True),
'paper_v3/caac-paper/results/map_v3_rel/map.jsonl':['/tmp/m4x/map_rel38.jsonl']+[p for p in allp if 'map' in os.path.basename(p) and p.endswith(('.jsonl','.jsonl.gz'))]}
ok=0;bad=[];ns=[];fixed=0
for c in C:
    parts=c['source'].split('/');cand=by[parts[-1]]
    cand=sorted(cand,key=lambda p:(not(c.get('sha256') and os.path.getsize(p)<4e7 and sha(p)==c['sha256']),-sum(a==b for a,b in zip(p.split('/')[::-1],parts[::-1]))))
    if parts[-1] in('marc_w2_200.jsonl','marc_w2b_200.jsonl'):cand=['/home/claude/marc/'+parts[-1]]
    cand=cand+ALIAS.get(c['source'],[])+EX
    if not cand:ns.append((c['id'],c['source']));continue
    r=None
    for p in cand:
        try:
            g,v=ev(c,p)
            if g:r=p;break
            last=v
        except Exception as e:last=repr(e)[:80]
    if r:
        ok+=1
        if c.get('sha256')!=sha(r):c['sha256']=sha(r);fixed+=1
    else:bad.append((c['id'],c['source'],str(last)[:90],c['expect']))
json.dump(C,open('claims_main_new.json','w'),indent=1,ensure_ascii=False)
print('claims',len(C),'ok',ok,'sha updated',fixed,'text missing',[c['id'] for c in C if c['text'] not in t]);print('BAD');[print(b) for b in bad];print('NOSRC',len(ns));[print(n) for n in ns]
