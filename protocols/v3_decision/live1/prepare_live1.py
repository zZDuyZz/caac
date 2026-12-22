"""Write the prompts of the live run. No reference answer goes into the output file.
Usage: python prepare_live1.py QIDS_FILE OUT.jsonl"""
import json
import sys


def items(questions, tok_small, tok_big):
    from build_pool import stable_seed
    from caac.data.prompts import build_chat_prompt, strip_template_bos
    from live_policy import SMALL
    for q in questions:
        yield {"qid": q["id"], "seed": stable_seed(SMALL, "gsm8k", q["id"]),
               "prompt_small": strip_template_bos(tok_small, build_chat_prompt(tok_small, q["question"])),
               "prompt_big": strip_template_bos(tok_big, build_chat_prompt(tok_big, q["question"]))}


if __name__ == "__main__":
    from transformers import AutoTokenizer
    from caac.data.benchmarks import load_benchmark
    from live_policy import BIG, SMALL
    want = [x.strip() for x in open(sys.argv[1]) if x.strip()]
    by = {p["id"]: p for p in load_benchmark("gsm8k", split="train")}
    missing = [q for q in want if q not in by]
    if missing:
        raise SystemExit(f"{len(missing)} question ids are not in GSM8K train, e.g. {missing[0]}")
    ts, tb = AutoTokenizer.from_pretrained(SMALL), AutoTokenizer.from_pretrained(BIG)
    with open(sys.argv[2], "w") as f:
        for it in items([by[q] for q in want], ts, tb):
            f.write(json.dumps(it) + "\n")
    print(f"{len(want)} prompts -> {sys.argv[2]}")
