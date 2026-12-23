"""Build the sample pool on GPU -- the ONE GPU artifact of PLAN_V2 v2.1.

For each question: 1 greedy (temperature=0) + n sampled completions from one
model, with prefill/decode token counts, finish_reason, per-completion seed and
a confidence feature. Writes one jsonl.gz per (model, dataset, split), in
RESUMABLE batches so a killed GPU rental loses nothing.

Grading (CAAC_MASTER §6.3): the PRIMARY grader is Math-Verify; ``answers_match``
is kept as the secondary verdict in ``correct_legacy``. Both are computed here so
the pool's numbers are authoritative right away. The raw generated TEXT is also
written to a sidecar ``<pool>.text.jsonl.gz`` so any grader / better extractor
can re-grade on CPU later without re-running the GPU (see regrade_pool.py).

Per-token signals (2026-11): a second sidecar ``<pool>.tok.jsonl.gz`` stores,
for greedy AND every sample, the chosen-token logprob and the DeepConf token
confidence (-mean top-k logprob); greedy also gets the top-k entropy. Needed for
(a) a cheap difficulty proxy = mean token prob of the first 32 greedy
tokens (also stored directly as ``conf_prefix32``), (b) offline DeepConf replay,
(c) prefix-based controller features. No extra GPU: vLLM already returns them.

Write order per batch: sidecars FIRST, pool LAST. The pool is the resume marker,
so a kill between writes can only duplicate a sidecar line (loaders dedupe by
query_id; content is identical because greedy is deterministic and samples are
seeded), never lose one.

Seeding (PLAN_V2 section 3 -- the fix for the whole seed saga; revised 2026-11):
  each question's seed base is derived from a stable sha256 of
  (model|dataset|qid) -- NOT Python hash(), which is per-process salted -- and
  spaced by 1024. Sample i is issued as its OWN request (n=1) with seed base+i.
  vLLM 0.7.3 (V0) used to split one n>1 request into seeds s, s+1, ...; the V1
  engine (default since 0.8, the only engine in 0.32) does not promise that, so
  relying on it would silently change which seed produced which sample. One
  request per sample makes the recorded seed the real seed on any version, and
  prefix caching still shares the prompt's prefill. Greedy is a separate
  temperature=0 request.

Confidence semantics: logprobs are requested with an explicit
``logprobs_mode`` (default ``raw_logprobs`` = the model's distribution BEFORE
temperature/top-p). The mode is written into every record and the manifest.
The prefix proxy (conf_prefix32) is computed on the GREEDY completion,
where raw and post-temperature coincide, so it means the same thing as on the
A2 pools. Pools built with vLLM 0.7.3 carry ``vllm_v0_post_temperature``.

Thinking: the chat template is always called with an explicit
``enable_thinking`` (off unless --thinking), see caac.data.prompts.

Multimodal checkpoints (Qwen3.5, Gemma 4): text-only prompts; the image/video/
audio budget is set to 0 per prompt (read from the model config) so the engine
does not reserve memory for encoders it will never run.

Usage:
  python build_pool.py --model Qwen/Qwen3.5-2B --dataset math500 \
      --n-samples 32 --max-tokens 1024 --out pools/math500_qs.jsonl.gz
  # new pool, faster config (DO NOT change config for an existing pool):
  python build_pool.py ... --max-num-seqs 512 --batch-size 300
  # re-run only specific questions (e.g. the ones that were truncated):
  python build_pool.py ... --qids-file truncated.txt --max-tokens 2048 --max-model-len 3072
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path


def stable_seed(model: str, dataset: str, qid: str, spacing: int = 1024) -> int:
    h = hashlib.sha256(f"{model}|{dataset}|{qid}".encode()).hexdigest()[:8]
    return (int(h, 16) % (2**31 // spacing)) * spacing


PREFIX_K = 32  # pre-registered: first 32 generated tokens (CAAC_MASTER §8.4)

# config sub-dicts that mark a modality encoder -> vLLM limit_mm_per_prompt keys
_MM_KEYS = {"vision_config": ("image", "video"), "audio_config": ("audio",)}


def sample_seeds(base: int, n: int) -> list[int]:
    """One seed per sample, one request per sample (see module docstring)."""
    return [base + i for i in range(n)]


def mm_limits_from_config(cfg: dict | None) -> dict | None:
    """Zero per-prompt budgets for every modality encoder the config declares.

    Pure, so it is unit-tested. Returns None for a text-only model, which tells
    the caller not to pass ``limit_mm_per_prompt`` at all (some engine versions
    reject the argument for models that have no multimodal processor).
    """
    if not cfg:
        return None
    out = {}
    for key, mods in _MM_KEYS.items():
        if cfg.get(key):
            for m in mods:
                out[m] = 0
    return out or None


def env_versions() -> dict:
    """Library + GPU versions for the manifest. Never raises."""
    out = {}
    for mod in ("vllm", "transformers", "torch"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception:                     # noqa: BLE001
            out[mod] = None
    try:
        import torch
        out["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:                         # noqa: BLE001
        out["gpu"] = None
    return out


# Environment variables that can change what the engine computes. Day 1 (2026-11-09) ran
# with VLLM_USE_FLASHINFER_SAMPLER=0 because the 'runtime' image has no nvcc; the day-1
# manifests do NOT record it (CAAC_MASTER §12.1) -- every later pool does.
ENV_FLAGS = ("VLLM_USE_FLASHINFER_SAMPLER", "VLLM_ATTENTION_BACKEND", "CUDA_VISIBLE_DEVICES")


def env_flags() -> dict:
    import os
    return {k: os.environ.get(k) for k in ENV_FLAGS}


# What defines a pool. A pool resumed with any of these changed would silently mix two
# protocols under one manifest (e.g. half the questions at one token cap, half at another).
PROTOCOL_KEYS = ("model", "dataset", "split", "n_samples", "temperature", "max_tokens",
                 "top_p", "top_k", "min_p", "presence_penalty",
                 "top_logprobs", "logprobs_mode", "thinking", "max_num_seqs", "max_model_len",
                 "grader", "qids_file", "batch_size", "env_flags", "versions")


def manifest_conflicts(old: dict, new: dict) -> list[str]:
    """Protocol fields whose value differs between a pool's manifest and this run.

    Keys absent from the old manifest (pools written before the key existed) are skipped.
    """
    return [f"{k}: pool has {old[k]!r}, this run has {new.get(k)!r}"
            for k in PROTOCOL_KEYS if k in old and old[k] != new.get(k)]


def decoding_kwargs(args) -> tuple[dict, dict]:
    """Extra SamplingParams keywords for the greedy request and for the samples.

    Only values that differ from the defaults are passed, so a pool built without these
    options sends vLLM exactly the requests it sent before they existed.
    """
    sample_kw: dict = {}
    if args.top_p != 1.0:
        sample_kw["top_p"] = args.top_p
    if args.top_k > 0:
        sample_kw["top_k"] = args.top_k
    if args.min_p > 0.0:
        sample_kw["min_p"] = args.min_p
    greedy_kw: dict = {}
    if args.presence_penalty != 0.0:
        sample_kw["presence_penalty"] = args.presence_penalty
        greedy_kw["presence_penalty"] = args.presence_penalty
    return greedy_kw, sample_kw


def mean_token_prob(logprobs: list[float]) -> float:
    if not logprobs:
        return 0.0
    return sum(math.exp(lp) for lp in logprobs) / len(logprobs)


def token_signals(token_ids, logprobs, top_k: int, with_entropy: bool):
    """Per-token signals from vLLM's per-position {token_id: Logprob} dicts.

    Pure (duck-typed: each Logprob needs ``.logprob`` and optionally ``.rank``),
    so it is unit-tested on CPU. Returns (lp, tc, ent):
      lp[i]  logprob of the CHOSEN token (None if vLLM omitted it -> skipped)
      tc[i]  DeepConf token confidence = -(1/k) * sum of the top-k logprobs
      ent[i] entropy of the top-k distribution renormalised (None if not asked)
    vLLM may add the chosen token as an extra (k+1)-th entry; we take the k
    best-ranked entries for tc/ent.
    """
    lp, tc, ent = [], [], []
    for tid, d in zip(token_ids, logprobs or []):
        if not d:
            continue
        if tid in d:
            lp.append(d[tid].logprob)
        items = list(d.values())
        if all(getattr(x, "rank", None) is not None for x in items):
            items = sorted(items, key=lambda x: x.rank)
        else:
            items = sorted(items, key=lambda x: -x.logprob)
        top = [x.logprob for x in items[:top_k]]
        tc.append(-sum(top) / len(top))
        if with_entropy:
            ps = [math.exp(v) for v in top]
            z = sum(ps) or 1.0
            ent.append(-sum((q / z) * math.log(q / z) for q in ps if q > 0))
    return lp, tc, (ent if with_entropy else None)


def _r(xs, nd=4):
    return [round(x, nd) for x in xs] if xs is not None else None


def completion_dict(answer_raw, answer_norm, gold, decode_tokens, finish_reason,
                    seed, lps, grader, answers_match):
    """Assemble ONE completion record (pure; no vLLM types) and grade it.

    answer_raw  : extracted-but-not-normalized answer (best for Math-Verify)
    answer_norm : normalized answer (what we store + feed answers_match)
    lps         : chosen-token logprobs in generation order
    Returns the dict stored in the pool.
    """
    from caac.eval.grade import grade
    legacy = bool(answer_norm is not None and answers_match(answer_norm, gold))
    primary = grade(gold, answer_raw if answer_raw is not None else answer_norm,
                    legacy_correct=legacy, mode=grader)
    return {
        "answer": answer_norm,
        "correct": bool(primary),
        "correct_legacy": legacy,
        "decode_tokens": decode_tokens,
        "finish_reason": finish_reason or "stop",
        "seed": seed,
        "confidence": mean_token_prob(lps),
        "mean_logprob": (sum(lps) / len(lps)) if lps else None,
        "answer_raw": answer_raw,
        "conf_prefix32": mean_token_prob(lps[:PREFIX_K]) if lps else None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--dataset", required=True, help="gsm8k | math500 | math_train | arc_challenge | ...")
    p.add_argument("--split", default="test")
    p.add_argument("--n-samples", type=int, default=32)
    p.add_argument("--n-questions", type=int, default=None, help="cap for pilot")
    p.add_argument("--temperature", type=float, default=0.7)
    # Decoding beyond temperature (2026-11-16). Defaults reproduce every earlier pool exactly:
    # nothing is passed to vLLM unless set. The vendor-recommended Qwen3.5 profiles use
    # top_k=20 and a presence penalty against endless repetition (model card, "Best Practices").
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=0, help="0 = off")
    p.add_argument("--min-p", type=float, default=0.0)
    p.add_argument("--presence-penalty", type=float, default=0.0,
                   help="applied to the samples AND the greedy answer (argmax of the same "
                        "penalised logits), so both follow one decoding protocol")
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--top-logprobs", type=int, default=5, help="top-k logprobs to store")
    p.add_argument("--batch-size", type=int, default=150, help="questions per generate() call")
    p.add_argument("--out", required=True)
    p.add_argument("--gpu-mem", type=float, default=0.90)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=None,
                   help="vLLM max_num_seqs; None = vLLM default (256). ONLY for a NEW pool.")
    p.add_argument("--qids-file", default=None,
                   help="txt file, one qid per line; only build those questions")
    p.add_argument("--grader", default="mathverify", choices=["mathverify", "legacy"],
                   help="primary grader for 'correct' (answers_match always kept in correct_legacy)")
    p.add_argument("--no-text", action="store_true",
                   help="do NOT write the <pool>.text.jsonl.gz sidecar (not recommended)")
    p.add_argument("--no-tok", action="store_true",
                   help="do NOT write the <pool>.tok.jsonl.gz per-token sidecar (not recommended)")
    p.add_argument("--thinking", action="store_true",
                   help="build the prompt with enable_thinking=True (thinking subset only)")
    p.add_argument("--logprobs-mode", default="raw_logprobs",
                   choices=["raw_logprobs", "processed_logprobs"],
                   help="vLLM V1 logprobs_mode; recorded in every record")
    p.add_argument("--allow-config-change", action="store_true",
                   help="resume a pool although its manifest disagrees with this run (not recommended)")
    args = p.parse_args()

    from vllm import LLM, SamplingParams
    from transformers import AutoTokenizer

    # project graders/loaders (patched versions must be in the repo)
    from caac.data.benchmarks import load_benchmark
    from caac.eval.answer_match import extract_answer, normalize_answer, answers_match
    from caac.eval.grade import mathverify_available
    from caac.pool.schema import (text_sidecar_path, token_sidecar_path, append_texts,
                                  repair_jsonl)
    from caac.data.prompts import build_chat_prompt, strip_template_bos, leading_bos_count

    if args.grader == "mathverify" and not mathverify_available():
        print("WARNING: --grader mathverify but math-verify not importable; "
              "'correct' will fall back to answers_match per item.", flush=True)

    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    sidecar = None if args.no_text else text_sidecar_path(outp)
    toksidecar = None if args.no_tok else token_sidecar_path(outp)

    problems = load_benchmark(args.dataset, split=args.split, n=args.n_questions)
    if args.qids_file:
        keep = {l.strip() for l in open(args.qids_file) if l.strip()}
        problems = [pr for pr in problems if pr["id"] in keep]
        print(f"qids-file: keep {len(problems)}/{len(keep)} questions", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model)

    def build_prompt(q: str) -> str:
        # same text as the A2 prompt for templates without a thinking switch; a BOS the
        # template writes as text is dropped so the engine adds exactly one (no-op for Qwen)
        return strip_template_bos(tok, build_chat_prompt(tok, q, thinking=args.thinking))

    # Exactly one BOS at the start, or none for tokenizers without one. Checked once on a real
    # prompt BEFORE the engine loads, so a wrong template costs seconds, not a pool.
    # Fatal only when the fix itself could be wrong: two BOS, or none after a template BOS was
    # dropped. A tokenizer that has a BOS id but neither adds nor templates it (unchanged path,
    # e.g. an existing pool) only gets a warning, so a running protocol is never stopped by this.
    if problems:
        raw = build_chat_prompt(tok, problems[0]["question"], thinking=args.thinking)
        dropped = strip_template_bos(tok, raw) != raw
        nb = leading_bos_count(tok, build_prompt(problems[0]["question"]))
        print(f"BOS at prompt start: {'none (tokenizer has no BOS)' if nb is None else nb}"
              f"{' (template BOS dropped, tokenizer adds it)' if dropped else ''}", flush=True)
        if nb is not None and (nb > 1 or (nb == 0 and dropped)):
            raise SystemExit(f"BOS count {nb} at the start of the prompt (want 1) -- fix the template before generating")
        if nb == 0:
            print("  WARN: tokenizer has a BOS token but the prompt starts without it (unchanged path)", flush=True)

    try:
        from transformers import AutoConfig
        model_cfg = AutoConfig.from_pretrained(args.model).to_dict()
    except Exception:                         # noqa: BLE001  (fake transformers in tests)
        model_cfg = None
    mm_limits = mm_limits_from_config(model_cfg)

    llm_kw = dict(model=args.model, gpu_memory_utilization=args.gpu_mem,
                  max_model_len=args.max_model_len, enable_prefix_caching=True,
                  logprobs_mode=args.logprobs_mode,
                  seed=0)  # engine seed harmless; per-request seeds below drive diversity
    if args.max_num_seqs:
        llm_kw["max_num_seqs"] = args.max_num_seqs
    if mm_limits:
        llm_kw["limit_mm_per_prompt"] = mm_limits
    llm = LLM(**llm_kw)
    conf_sem = f"vllm_v1_{args.logprobs_mode}"

    # --- resume: which qids already have a complete record on disk ---
    for pth in (outp, sidecar, toksidecar):
        if pth is not None:
            kept, fixed = repair_jsonl(pth)
            if fixed:
                print(f"REPAIRED {pth}: kept {kept} complete lines (the tail was cut by a kill)",
                      flush=True)
    done = set()
    if outp.exists():
        import gzip
        op = gzip.open(outp, "rt") if str(outp).endswith(".gz") else open(outp)
        with op as f:
            for line in f:
                try:
                    done.add(json.loads(line)["query_id"])
                except Exception:
                    pass
    todo = [pr for pr in problems if pr["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to go -> {outp}", flush=True)

    manifest = {
        "model": args.model, "dataset": args.dataset, "split": args.split,
        "n_samples": args.n_samples, "temperature": args.temperature,
        "top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p,
        "presence_penalty": args.presence_penalty,
        "max_tokens": args.max_tokens, "top_logprobs": args.top_logprobs,
        "engine": "vllm_v1", "logprobs_mode": args.logprobs_mode,
        "confidence_semantics": conf_sem,
        "seeding": "one request per sample, seed = stable_seed(model|dataset|qid) + i",
        "thinking": args.thinking, "chat_template_kwargs": {"enable_thinking": args.thinking},
        "limit_mm_per_prompt": mm_limits,
        "versions": env_versions(),
        "max_num_seqs": args.max_num_seqs, "max_model_len": args.max_model_len,
        "env_flags": env_flags(),
        "grader": args.grader, "has_text_sidecar": not args.no_text,
        "has_token_sidecar": not args.no_tok, "prefix_k": PREFIX_K,
        "qids_file": args.qids_file,
        "batch_size": args.batch_size,
    }
    mpath = Path(str(outp) + ".manifest.json")
    old = json.loads(mpath.read_text()) if mpath.exists() else {}
    if done and old:
        bad = manifest_conflicts(old, manifest)
        if bad and not args.allow_config_change:
            raise SystemExit(f"REFUSING to resume {outp}: it already holds {len(done)} questions "
                             "generated under a different configuration:\n  " + "\n  ".join(bad) +
                             "\nUse a new --out (or delete the pool and its sidecars) to start over.")
        if bad:
            print("WARNING: resuming across a configuration change:\n  " + "\n  ".join(bad), flush=True)
            manifest["config_changes"] = old.get("config_changes", []) + [bad]
    # generation time and tokens of this pool so far, for run-time forecasts (cap_curve.py)
    thr = dict(old.get("throughput") or {"gen_seconds": 0.0, "decode_tokens": 0}) if done else \
        {"gen_seconds": 0.0, "decode_tokens": 0}
    manifest["throughput"] = thr
    mpath.write_text(json.dumps(manifest, indent=2))

    import gzip
    def append(records: list[str]):
        op = gzip.open(outp, "at") if str(outp).endswith(".gz") else open(outp, "a")
        with op as f:
            for r in records:
                f.write(r + "\n")

    greedy_kw, sample_kw = decoding_kwargs(args)
    for start in range(0, len(todo), args.batch_size):
        batch = todo[start:start + args.batch_size]
        prompts = [build_prompt(pr["question"]) for pr in batch]
        prefill = [len(tok(pr_text).input_ids) for pr_text in prompts]

        t_gen = time.time()
        greedy_sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens,
                                   logprobs=args.top_logprobs, **greedy_kw)
        greedy_out = llm.generate(prompts, greedy_sp)

        # one request per sample (n=1, explicit seed); regrouped per question below
        n = args.n_samples
        s_prompts, sps = [], []
        for pr, text in zip(batch, prompts):
            for sd in sample_seeds(stable_seed(args.model, args.dataset, pr["id"]), n):
                s_prompts.append(text)
                sps.append(SamplingParams(n=1, temperature=args.temperature,
                                          max_tokens=args.max_tokens,
                                          logprobs=args.top_logprobs, seed=sd, **sample_kw))
        flat = llm.generate(s_prompts, sps) if n > 0 else []
        sample_outs = [[o.outputs[0] for o in flat[i * n:(i + 1) * n]]
                       for i in range(len(batch))]
        dt_gen = time.time() - t_gen
        n_tok = sum(len(g.outputs[0].token_ids) for g in greedy_out) + \
            sum(len(o.token_ids) for so in sample_outs for o in so)

        records, texts, toks = [], [], []
        for pr, pf, g, so in zip(batch, prefill, greedy_out, sample_outs):
            def one(o, seed=None, is_greedy=False):
                txt = o.text
                raw = extract_answer(txt)
                ans = normalize_answer(raw) if raw is not None else None
                lp, tc, ent = token_signals(o.token_ids, o.logprobs, args.top_logprobs,
                                            with_entropy=is_greedy)
                d = completion_dict(raw, ans, pr["answer"], len(o.token_ids),
                                    o.finish_reason, seed, lp, args.grader, answers_match)
                t = {"lp": _r(lp), "tc": _r(tc)}
                if is_greedy:
                    t["ent"] = _r(ent)
                return d, txt, t
            g_d, g_txt, g_t = one(g.outputs[0], is_greedy=True)
            seeds = sample_seeds(stable_seed(args.model, args.dataset, pr["id"]), n)
            s_trip = [one(c, seed=sd) for sd, c in zip(seeds, so)]
            rec = {
                "query_id": pr["id"], "dataset": args.dataset, "model": args.model,
                "gold": pr["answer"], "prompt_tokens": pf,
                "greedy": g_d,
                "samples": [d for d, _, _ in s_trip],
                "temperature": args.temperature,
                "decoding": {"top_p": args.top_p, "top_k": args.top_k, "min_p": args.min_p,
                             "presence_penalty": args.presence_penalty},
                "confidence_semantics": conf_sem,
                "schema_version": "1.0",
            }
            records.append(json.dumps(rec, ensure_ascii=False))
            if sidecar is not None:
                texts.append({"query_id": pr["id"], "greedy_text": g_txt,
                              "sample_texts": [t for _, t, _ in s_trip]})
            if toksidecar is not None:
                toks.append({"query_id": pr["id"], "greedy": g_t,
                             "samples": [t for _, _, t in s_trip]})

        # sidecars FIRST, pool LAST (pool = resume marker; see module docstring)
        if sidecar is not None:
            append_texts(sidecar, texts)
        if toksidecar is not None:
            append_texts(toksidecar, toks)
        append(records)
        thr["gen_seconds"] = round(thr["gen_seconds"] + dt_gen, 1)
        thr["decode_tokens"] += n_tok
        thr["tok_per_s"] = round(thr["decode_tokens"] / max(thr["gen_seconds"], 1e-9), 1)
        mpath.write_text(json.dumps(manifest, indent=2))
        print(f"wrote {start + len(batch)}/{len(todo)}  ({n_tok} tokens in {dt_gen:.0f}s = "
              f"{n_tok / max(dt_gen, 1e-9):.0f} tok/s)", flush=True)

    print("done", flush=True)


if __name__ == "__main__":
    main()
