"""C4: every number in the paper that comes from a result file is checked against that file.
Usage: python claims_check.py CLAIMS.json PAPER_DIR DATA_ROOT
Each claim: {"id", "tex": file under PAPER_DIR, "text": exact string that must occur in it,
             "source": path under DATA_ROOT, "sha256": expected hash of the source (or null),
             "expr": Python expression on `d` (the loaded JSON, or a list of JSON lines for .jsonl),
             "fmt": format string applied to the value, which must equal "expect", "expect": string}
Exit code 1 if any claim fails."""
import gzip, hashlib, json, sys
from pathlib import Path


def load(p):
    op = gzip.open if p.suffix == ".gz" else open
    with op(p, "rt", encoding="utf-8") as f:
        if p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz"):
            return [json.loads(l) for l in f]
        return json.load(f)


def main():
    claims, paper, root = json.load(open(sys.argv[1], encoding="utf-8")), Path(sys.argv[2]), Path(sys.argv[3])
    cache, bad = {}, 0
    for c in claims:
        msgs = []
        tex = (paper / c["tex"]).read_text(encoding="utf-8")
        if c["text"] not in tex:
            msgs.append("text not found in " + c["tex"])
        src = root / c["source"]
        if not src.exists():
            msgs.append("source missing")
        else:
            h = hashlib.sha256(src.read_bytes()).hexdigest()
            if c.get("sha256") and h != c["sha256"]:
                msgs.append(f"source hash {h[:12]} != {c['sha256'][:12]}")
            if src not in cache:
                cache[src] = load(src)
            try:
                v = eval(c["expr"], {"d": cache[src], "sum": sum, "len": len, "max": max, "min": min})
                got = c["fmt"].format(v)
                if got != c["expect"]:
                    msgs.append(f"value {got} != {c['expect']}")
            except Exception as e:  # noqa: BLE001
                msgs.append(f"expr error: {e}")
        print(("FAIL " if msgs else "ok   ") + c["id"] + ("  " + "; ".join(msgs) if msgs else ""))
        bad += bool(msgs)
    print(f"{len(claims) - bad}/{len(claims)} claims ok")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
