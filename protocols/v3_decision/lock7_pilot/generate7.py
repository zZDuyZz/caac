"""Usage: python generate7.py TAG OUT_DIR
One model, all prompts. Draw 0 is greedy; draws 1.. are samples at temperature 1.0, top_p 0.95, one seed per question and draw.
Thinking mode is off. Writes TAG.draw{d}.jsonl in blocks, so a stopped run continues. Never opens gold.json."""
import hashlib, json, sys, time
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig, AutoTokenizer
from vllm import LLM, SamplingParams
import common7 as c
from build_pool import mm_limits_from_config

BLOCK = 2500


def seed(model, qid, d):
    return int(hashlib.sha256(f"{model}|{qid}|{d}".encode()).hexdigest()[:8], 16) % 2**31


def main(tag, out):
    out = Path(out); model, _, draws = c.MODELS[tag]
    P = c.read_jsonl(out / "prompts.jsonl")
    todo = {}
    for d in range(draws):
        f = out / f"{tag}.draw{d}.jsonl"
        kept = c.read_jsonl(f)
        if f.exists():                                  # drop a line cut by an interruption
            f.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        have = {r["id"] for r in kept}
        todo[d] = [p for p in P if p["id"] not in have]
    if not any(todo.values()):
        print(tag, "is complete"); return
    mf = out / "models.json"; M = json.loads(mf.read_text()) if mf.exists() else {}
    sha = M.get(tag, {}).get("revision") or HfApi().model_info(model).sha
    path = snapshot_download(model, revision=sha, ignore_patterns=["*.gguf", "*.onnx", "original/*"])
    M[tag] = {"model": model, "revision": sha}; mf.write_text(json.dumps(M, indent=1))
    tok = AutoTokenizer.from_pretrained(path)
    ids = {p["id"]: list(tok.apply_chat_template([{"role": "user", "content": p["prompt"]}], tokenize=True, add_generation_prompt=True,
                                                 enable_thinking=False, return_dict=True)["input_ids"]) for p in P}
    first = ids[P[0]["id"]]
    bos = tok.bos_token_id
    if bos is not None and first[:2] == [bos, bos]:
        sys.exit("two BOS tokens at the start of the prompt. Stop.")
    print(tag, "prompt ends with:", repr(tok.decode(first[-12:])), "| longest prompt:", max(map(len, ids.values())), "tokens")
    kw = dict(model=path, gpu_memory_utilization=0.90, max_model_len=c.CAP + 4096, max_num_seqs=512, enable_prefix_caching=False, seed=0)
    mm = mm_limits_from_config(AutoConfig.from_pretrained(path).to_dict())
    if mm:
        kw["limit_mm_per_prompt"] = mm
    llm = LLM(**kw)
    for d in range(draws):
        for a in range(0, len(todo[d]), BLOCK):
            B = todo[d][a:a + BLOCK]
            sp = [SamplingParams(temperature=0.0, max_tokens=c.CAP) if d == 0 else
                  SamplingParams(temperature=1.0, top_p=0.95, max_tokens=c.CAP, seed=seed(model, p["id"], d)) for p in B]
            t = time.time(); R = llm.generate([{"prompt_token_ids": ids[p["id"]]} for p in B], sp); t = time.time() - t
            n = 0
            with open(out / f"{tag}.draw{d}.jsonl", "a", encoding="utf-8") as f:
                for p, r in zip(B, R):
                    o = r.outputs[0]; k = len(o.token_ids); n += k
                    f.write(json.dumps({"id": p["id"], "text": o.text, "out": k, "in": len(ids[p["id"]]), "finish": o.finish_reason}, ensure_ascii=False) + "\n")
            with open(out / "timing.jsonl", "a") as f:
                f.write(json.dumps({"tag": tag, "draw": d, "questions": len(B), "tokens": n, "seconds": round(t, 2)}) + "\n")
            print(f"{tag} draw {d}: {len(B)} questions, {n} tokens, {t:.0f} s, {n / t:.0f} tokens/s", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
