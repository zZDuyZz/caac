"""Usage: python generate_lock7.py small|big OUT_DIR
One model, one greedy answer per question, in timed blocks. A block is written whole, with its time, so a stopped run
repeats only the block it was in. Never opens gold.json."""
import json, os, random, sys, time
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
import vllm
from vllm import LLM, SamplingParams
import common7 as c
from build_pool import mm_limits_from_config

L = json.load(open(Path(__file__).resolve().parent / "lock7.json"))


def blocks(P):
    """The questions in a fixed random order, cut into equal blocks; both models get the same blocks."""
    P = sorted(P, key=lambda p: p["id"]); random.Random(L["shuffle_seed"]).shuffle(P)
    k = L["blocks"]
    return [P[len(P) * i // k: len(P) * (i + 1) // k] for i in range(k)]


def main(tag, out):
    out = Path(out); m = L[tag]
    if vllm.__version__.split("+")[0] != L["engine"]["vllm"]:
        sys.exit(f"vLLM {vllm.__version__} is not the registered {L['engine']['vllm']}. Stop.")
    B = blocks(c.read_jsonl(out / "prompts.jsonl"))
    todo = [i for i in range(len(B)) if not (out / f"{tag}.block{i}.json").exists()]
    if not todo:
        print(tag, "is complete"); return
    path = snapshot_download(m["model"], revision=m["revision"], ignore_patterns=["*.gguf", "*.onnx", "original/*"])
    tok = AutoTokenizer.from_pretrained(path)
    ids = lambda p: list(tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, return_dict=True)["input_ids"])
    e = L["engine"]
    kw = dict(model=path, gpu_memory_utilization=e["gpu_memory_utilization"], max_model_len=e["max_model_len"],
              max_num_seqs=e["max_num_seqs"], enable_prefix_caching=e["prefix_caching"], seed=0)
    mm = mm_limits_from_config(AutoConfig.from_pretrained(path).to_dict())
    if mm:
        kw["limit_mm_per_prompt"] = mm
    llm = LLM(**kw)
    sp = SamplingParams(temperature=L["decoding"]["temperature"], max_tokens=L["decoding"]["max_tokens"])
    W = c.read_jsonl(out / "warm" / "prompts.jsonl")[:200]                        # pilot questions, never used in the audit
    llm.generate([{"prompt_token_ids": ids(p)} for p in W], sp)
    for i in todo:
        X = [ids(p) for p in B[i]]
        a = time.time(); R = llm.generate([{"prompt_token_ids": x} for x in X], sp); b = time.time()
        rows = [{"id": p["id"], "text": r.outputs[0].text, "out": len(r.outputs[0].token_ids), "in": len(x),
                 "finish": r.outputs[0].finish_reason} for p, x, r in zip(B[i], X, R)]
        t = out / f"{tag}.block{i}.tmp"
        t.write_text(json.dumps({"tag": tag, "block": i, "t0": a, "t1": b, "rows": rows}, ensure_ascii=False), encoding="utf-8")
        os.replace(t, out / f"{tag}.block{i}.json")
        n = sum(r["out"] for r in rows)
        print(f"{tag} block {i + 1} of {len(B)}: {len(rows)} questions, {n} tokens, {b - a:.0f} s, {n / (b - a):.0f} tokens/s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
