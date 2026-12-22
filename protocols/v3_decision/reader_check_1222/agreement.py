"""First-pass agreement of the authors on the 188 items (verdicts.csv). Writes agreement.json. Standard library only."""
import collections, csv, json
from pathlib import Path
H = Path(__file__).resolve().parent
rows = list(csv.DictReader((H / "verdicts.csv").open()))
def group(i):
    return "flags" if i.startswith("L4") else "cheap" if i.startswith("L5-S") else "gpt4"
out = {}
for g in ("all", "flags", "cheap", "gpt4"):
    x = [r for r in rows if g in ("all", group(r["item"]))]
    n = len(x)
    a = collections.Counter(r["first_pass_a"] for r in x)
    b = collections.Counter(r["first_pass_b"] for r in x)
    po = sum(r["first_pass_a"] == r["first_pass_b"] for r in x) / n
    pe = sum(a[c] * b[c] for c in a) / n / n
    out[g] = {"n": n, "agree": round(po * n), "percent": round(100 * po, 1), "kappa": round((po - pe) / (1 - pe), 2),
              "settled": dict(sorted(collections.Counter(r["settled"] for r in x).items()))}
(H / "agreement.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out))
