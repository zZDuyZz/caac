"""How the question lists and the gate reference were made (run once, before the freeze).
Usage: python build_inputs.py REPO_ROOT LOCK4_OUT_DIR"""
import gzip
import json
import random
import sys
from pathlib import Path

root, l4, here = Path(sys.argv[1]), Path(sys.argv[2]), Path(__file__).resolve().parent


def ids(p):
    return {x.strip() for x in open(p) if x.strip()}


a3 = ids(root / "qids/a3_gsm8k_train.txt")
lock4 = ids(root / "protocols/v3_decision/confirm_c/qids_lock4_gsm8k_train_2000.txt")
new = [f"gsm8k_train_{i}" for i in range(7473) if f"gsm8k_train_{i}" not in a3 | lock4]
random.Random(20261222).shuffle(new)
(here / "qids_live1_gsm8k_train_3973.txt").write_text("\n".join(new) + "\n")

gate = random.Random(20261222).sample(sorted(lock4), 200)
(here / "qids_gate_lock4_200.txt").write_text("\n".join(gate) + "\n")
recs = {m: {} for m in ("qs", "qb")}
for m in recs:
    for line in gzip.open(l4 / f"gsm8k_train_{m}.jsonl.gz", "rt"):
        r = json.loads(line)
        recs[m][r["query_id"]] = r


def part(r, c, cap):
    return {"answer": c["answer_raw"] or c["answer"], "tokens": min(c["decode_tokens"], cap), "prompt_tokens": r["prompt_tokens"]}


rows = {q: {"small_greedy": part(recs["qs"][q], recs["qs"][q]["greedy"], 1024),
            "small_sample": part(recs["qs"][q], recs["qs"][q]["samples"][0], 1024),
            "big_greedy": part(recs["qb"][q], recs["qb"][q]["greedy"], 8192)} for q in gate}
limits = {"token_ratio": [0.9, 1.1], "same_answer": {"small_greedy": 0.88, "small_sample": 0.75, "big_greedy": 0.93}}
(here / "gate_ref.json").write_text(json.dumps({"limits": limits, "rows": rows}, indent=0) + "\n")
print(len(new), len(gate))
