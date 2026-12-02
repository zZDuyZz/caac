"""Rule-based draw of 2 pairs from distinct families. Seed = sha256 of candidates.json (fixed before the draw)."""
import json,hashlib,random,sys
raw=open("candidates.json","rb").read(); h=hashlib.sha256(raw).hexdigest()
c=[x for x in json.loads(raw)["candidates"] if x["eligible"]]
rng=random.Random(int(h,16)); pick=rng.sample(c,2)
print("candidates sha256",h); print("eligible",[x["family"] for x in c])
for p in pick: print("PAIR",p["family"],p["small"],"->",p["big"])
