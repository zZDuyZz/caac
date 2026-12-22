"""The certified Lock 4 policy as a running system: k2_tau0.75_cut1024_escalate.

One question:
  1. two calls to the small model at the same time: the greedy answer (draw 0) and one sample at
     T = 1 (draw 1), each stopped after 1,024 tokens;
  2. if both finished and their answers agree (the comparison never sees a reference), serve the
     greedy answer;
  3. otherwise call the big model (greedy, cap 8,192) and serve its answer.
This file holds the decision and the HTTP calls. It never reads a reference answer.
"""
from __future__ import annotations

import asyncio
import time

SMALL, BIG = "microsoft/Phi-4-mini-instruct", "microsoft/phi-4"
CUT, CAP_BIG = 1024, 8192


def greedy_request(model: str, prompt: str, max_tokens: int) -> dict:
    # every sampling field is explicit: the server would otherwise fill gaps from generation_config.json
    return {"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0.0, "top_p": 1.0,
            "top_k": 0, "min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0.0,
            "frequency_penalty": 0.0}


def sample_request(model: str, prompt: str, max_tokens: int, seed: int) -> dict:
    return {**greedy_request(model, prompt, max_tokens), "temperature": 1.0, "seed": seed}


def answer_of(text: str) -> tuple[str | None, str | None]:
    from caac.eval.answer_match import extract_answer, normalize_answer
    raw = extract_answer(text)
    return raw, (normalize_answer(raw) if raw is not None else None)


def agree(draws: list[dict]) -> bool:
    """True when both draws finished and give the same answer (same comparison as the replay's vote)."""
    from caac.eval.grade import answer_clusters
    raw = []
    for d in draws:
        if d["finish"] == "length":
            return False
        a, norm = answer_of(d["text"])
        if norm is None:
            return False
        raw.append(a or norm)
    ids = answer_clusters(raw)
    return ids[0] is not None and all(i == ids[0] for i in ids)


async def call(session, url: str, body: dict, tries: int = 5) -> dict:
    last = None
    for t in range(tries):
        t0 = time.time()
        try:
            async with session.post(url + "/v1/completions", json=body) as r:
                js = await r.json()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {str(js)[:300]}")
            c, u = js["choices"][0], js["usage"]
            return {"text": c["text"], "finish": c["finish_reason"], "out": u["completion_tokens"],
                    "in": u["prompt_tokens"], "t0": t0, "t1": time.time(), "tries": t + 1}
        except Exception as e:                                                      # noqa: BLE001
            last = e
            await asyncio.sleep(2 ** t)
    raise RuntimeError(f"request failed {tries} times: {last}")


async def run_policy(session, urls: dict, item: dict) -> dict:
    t0 = time.time()
    draws = list(await asyncio.gather(
        call(session, urls["small"], greedy_request(SMALL, item["prompt_small"], CUT)),
        call(session, urls["small"], sample_request(SMALL, item["prompt_small"], CUT, item["seed"]))))
    ok = agree(draws)
    big = None if ok else await call(session, urls["big"], greedy_request(BIG, item["prompt_big"], CAP_BIG))
    return {"qid": item["qid"], "served": "small" if ok else "big", "small": draws, "big": big,
            "t0": t0, "t1": time.time()}


async def run_big(session, urls: dict, item: dict) -> dict:
    t0 = time.time()
    big = await call(session, urls["big"], greedy_request(BIG, item["prompt_big"], CAP_BIG))
    return {"qid": item["qid"], "served": "big", "small": [], "big": big, "t0": t0, "t1": time.time()}


ARMS = {"policy": run_policy, "big_only": run_big}
