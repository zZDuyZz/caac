import json,sys,collections
rows=[json.loads(l) for l in open(sys.argv[1])]
print("configs",len(rows),collections.Counter(r['clean'] for r in rows),"no feasible",sum(not r['any_feasible'] for r in rows))
out={}
for k in ("S","Ls","Lb"):
    for f in (0.02,0.05,0.10):
        key=f"{k}|{f}";tot=same=0;wg=wg_n=0;wgnb=wgnb_n=0;lost=lost_n=0
        trans=collections.Counter()
        for r in rows:
            for v,ch,fe in r['runs'][key]:
                tot+=1;same+=(v==r['clean']);trans[(r['clean'][:2],v[:2])]+=1
                if not r['any_feasible']:
                    wg_n+=1;wg+=(v=='GO' and fe is False)
                    if r['z_best']<=3: wgnb_n+=1;wgnb+=(v=='GO')
                if r['clean']=='GO':
                    lost_n+=1;lost+=(v!='GO')
        out[key]=dict(same=same/tot,wrongGO=(wg,wg_n),wrongGO_near=(wgnb,wgnb_n),lostGO=(lost,lost_n))
        print(key,f"same {same/tot:.3f} wrongGO {wg}/{wg_n} near3SE {wgnb}/{wgnb_n} lostGO {lost}/{lost_n}")
json.dump(out,open(sys.argv[2],'w'),indent=1)
