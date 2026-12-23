"""After Lock 7: time the large model on exactly the questions that the policy escalates, as one batch.
Usage: python run_esc.py LOCK7_OUT_DIR. The escalated questions are read from the small model's replies only (cut or no letter);
no reference answer is opened. Same engine settings as Lock 7; two timed repetitions after a warm-up."""
import json, os, sys, time
from pathlib import Path
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
import common7 as c
from build_pool import mm_limits_from_config

L = json.load(open(Path(__file__).resolve().parents[1] / "lock7" / "lock7.json"))
REPS = 2


def main(out):
    out = Path(out); m, e = L["big"], L["engine"]
    small = [r for i in range(L["blocks"]) for r in json.load(open(out / f"small.block{i}.json", encoding="utf-8"))["rows"]]
    esc = {r["id"] for r in small if c.answer(r["text"], r["finish"]) is None}
    P = [p for p in c.read_jsonl(out / "prompts.jsonl") if p["id"] in esc]
    print(len(P), "escalated questions of", len(small), flush=True)
    todo = [k for k in range(REPS) if not (out / f"esc_rep{k}.json").exists()]
    if not todo:
        print("complete"); return
    path = snapshot_download(m["model"], revision=m["revision"], ignore_patterns=["*.gguf", "*.onnx", "original/*"])
    tok = AutoTokenizer.from_pretrained(path)
    ids = lambda p: list(tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, return_dict=True)["input_ids"])
    kw = dict(model=path, gpu_memory_utilization=e["gpu_memory_utilization"], max_model_len=e["max_model_len"],
              max_num_seqs=e["max_num_seqs"], enable_prefix_caching=e["prefix_caching"], seed=0)
    mm = mm_limits_from_config(AutoConfig.from_pretrained(path).to_dict())
    if mm:
        kw["limit_mm_per_prompt"] = mm
    llm = LLM(**kw)
    sp = SamplingParams(temperature=L["decoding"]["temperature"], max_tokens=L["decoding"]["max_tokens"])
    W = c.read_jsonl(out / "warm" / "prompts.jsonl")[:200]
    llm.generate([{"prompt_token_ids": ids(p)} for p in W], sp)
    X = [ids(p) for p in P]
    for k in todo:
        a = time.time(); R = llm.generate([{"prompt_token_ids": x} for x in X], sp); b = time.time()
        rows = [{"id": p["id"], "out": len(r.outputs[0].token_ids), "finish": r.outputs[0].finish_reason, "text": r.outputs[0].text}
                for p, r in zip(P, R)]
        t = out / f"esc_rep{k}.tmp"; t.write_text(json.dumps({"rep": k, "t0": a, "t1": b, "rows": rows}, ensure_ascii=False), encoding="utf-8")
        os.replace(t, out / f"esc_rep{k}.json")
        n = sum(r["out"] for r in rows)
        print(f"repetition {k + 1}: {len(rows)} questions, {n} tokens, {b - a:.0f} s, {n / (b - a):.0f} tokens/s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
