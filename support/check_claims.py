"""Recompute the numbers of the paper from the result files of this repository.
Usage (from the repository root): python support/check_claims.py [main.tex [main_full.tex ...]]
Each entry of support/claims_main.json names a text of the paper, a result file, an expression over that file and the expected value.
With .tex files given, the script also checks that every text occurs in one of them (the paper, or its extended version
in support/extended), and counts how many occur in the first. Standard library only."""
import collections, gzip, hashlib, json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
claims = json.loads((ROOT / "support" / "claims_main.json").read_text(encoding="utf-8"))
texs = [Path(x).read_text(encoding="utf-8") for x in sys.argv[1:]]
tex = "\n".join(texs) if texs else None
in_first = 0
memo = {}
def load(rel):
    if rel not in memo:
        raw = (ROOT / rel).read_bytes()
        s = (gzip.decompress(raw) if rel.endswith(".gz") else raw).decode("utf-8")
        name = rel[:-3] if rel.endswith(".gz") else rel
        if name.endswith(".jsonl"):
            d = [json.loads(x) for x in s.splitlines() if x.strip()]
        else:
            try: d = json.loads(s)
            except ValueError: d = s
        # a checkout that turned LF into CRLF (Windows, autocrlf) must not count as a changed file
        h = hashlib.sha256(raw).hexdigest()
        alt = hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() if not rel.endswith(".gz") else h
        memo[rel] = (d, (h, alt))
    return memo[rel]
ok, bad = 0, []
for c in claims:
    try:
        d, h = load(c["source"])
        v = eval(c["expr"], {"d": d, "json": json, "math": math, "collections": collections})
        seen = {str(v)}
        try: seen.add(c.get("fmt", "{}").format(v))
        except Exception: pass
        good = str(c["expect"]) in seen and c["sha256"] in h
        why = f"got {str(v)[:120]}, expected {c['expect']}" if str(c["expect"]) not in seen else "file hash differs"
        if good and tex is not None and c["text"] not in tex: good, why = False, "text not in the .tex files"
        if good and texs and c["text"] in texs[0]: in_first += 1
    except Exception as e:
        good, why = False, repr(e)
    ok += good
    if not good: bad.append((c["id"], c["source"], why))
print(f"{ok} of {len(claims)} numbers reproduced")
if len(texs) > 1: print(f"{in_first} of them in {sys.argv[1]}, the rest in the extended version")
for b in bad: print(*b, sep=" | ")
sys.exit(bool(bad))
