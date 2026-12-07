"""Check a directory of pools against data_manifest.json.

  python scripts/verify_data.py data_manifest.json POOLS_DIR [--group public_pools|studyb_pools]

public_pools: POOLS_DIR/<pool>/{meta.json,rows.jsonl.gz}
studyb_pools: POOLS_DIR/<H1|H2>/<pool>/{meta.json,rows.jsonl.gz}  (keys look like H1/phi_gsm8k/rows.jsonl.gz)
Exit code 0 only if every listed file exists and its sha256 matches.
"""
import hashlib, json, sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv):
    group = "public_pools"
    if "--group" in argv:
        i = argv.index("--group"); group = argv[i + 1]; del argv[i:i + 2]
    man = json.load(open(argv[0], encoding="utf-8"))
    root = Path(argv[1])
    bad = ok = 0
    if group == "public_pools":
        items = [(f"{p}/{f}", s) for p, d in man[group].items() for f, s in d["sha256"].items()]
    else:
        items = list(man[group].items())
    for rel, want in items:
        p = root / rel
        if not p.exists():
            print("MISSING ", rel); bad += 1
        elif sha(p) != want:
            print("MISMATCH", rel); bad += 1
        else:
            ok += 1
    print(f"{ok} ok, {bad} not ok ({group})")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
