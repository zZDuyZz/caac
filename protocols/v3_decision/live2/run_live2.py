"""Drive the servers of live run 2. Never reads a reference answer.
  python run_live2.py gate PROMPTS_GATE.jsonl gate_ref2.json OUTDIR
  python run_live2.py main PROMPTS_LIVE.jsonl OUTDIR [SCALE]        (SCALE < 1 shortens every cell, for the dry run)"""
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live1"))
from live_policy import (BIG, CAP_BIG, CUT, SMALL, agree, answer_of, call, greedy_request, run_big,  # noqa: E402
                         run_policy, sample_request)
from run_live1 import URLS, pool, read, session  # noqa: E402

THRESHOLD = -32.0
CELLS = [(16, 500), (64, 2000), (256, 3973)]
ARMS = ["big_only", "small_only", "one_answer", "policy", "policy_noseed"]
KEEP_TEXT = {(256, "big_only"), (256, "one_answer")}


async def small_scored(s, urls, item, tries=5):
    """The greedy answer of the small model with the sum of its token log-probabilities."""
    body = {**greedy_request(SMALL, item["prompt_small"], CUT), "logprobs": 1}
    last = None
    for t in range(tries):
        t0 = time.time()
        try:
            async with s.post(urls["small"] + "/v1/completions", json=body) as r:
                js = await r.json()
                if r.status != 200:
                    raise RuntimeError(f"HTTP {r.status}: {str(js)[:300]}")
            c, u = js["choices"][0], js["usage"]
            lp = c["logprobs"]["token_logprobs"]
            if len(lp) != u["completion_tokens"] or any(x is None for x in lp):
                raise RuntimeError(f"{len(lp)} log-probabilities for {u['completion_tokens']} tokens")
            return {"text": c["text"], "finish": c["finish_reason"], "out": u["completion_tokens"], "in": u["prompt_tokens"],
                    "score": sum(lp), "t0": t0, "t1": time.time(), "tries": t + 1}
        except Exception as e:                                                      # noqa: BLE001
            last = e
            await asyncio.sleep(2 ** t)
    raise RuntimeError(f"request failed {tries} times: {last}")


def serve_small(d):
    return d["finish"] != "length" and answer_of(d["text"])[1] is not None and d["score"] > THRESHOLD


async def run_one(s, urls, item):
    t0 = time.time()
    d = await small_scored(s, urls, item)
    ok = serve_small(d)
    big = None if ok else await call(s, urls["big"], greedy_request(BIG, item["prompt_big"], CAP_BIG))
    return {"qid": item["qid"], "served": "small" if ok else "big", "small": [d], "big": big, "t0": t0, "t1": time.time()}


async def run_small(s, urls, item):
    t0 = time.time()
    d = await call(s, urls["small"], greedy_request(SMALL, item["prompt_small"], CUT))
    return {"qid": item["qid"], "served": "small", "small": [d], "big": None, "t0": t0, "t1": time.time()}


async def run_noseed(s, urls, item):
    t0 = time.time()
    req = sample_request(SMALL, item["prompt_small"], CUT, 0)
    del req["seed"]
    draws = list(await asyncio.gather(call(s, urls["small"], greedy_request(SMALL, item["prompt_small"], CUT)),
                                      call(s, urls["small"], req)))
    ok = agree(draws)
    big = None if ok else await call(s, urls["big"], greedy_request(BIG, item["prompt_big"], CAP_BIG))
    return {"qid": item["qid"], "served": "small" if ok else "big", "small": draws, "big": big, "t0": t0, "t1": time.time()}


RUN = {"big_only": run_big, "small_only": run_small, "one_answer": run_one, "policy": run_policy, "policy_noseed": run_noseed}


def slim(r, text):
    calls = r["small"] + ([r["big"]] if r["big"] else [])
    o = {"qid": r["qid"], "served_small": int(r["served"] == "small"), "small_out": sum(d["out"] for d in r["small"]),
         "big_out": r["big"]["out"] if r["big"] else 0, "seconds": round(r["t1"] - r["t0"], 4),
         "retries": sum(d["tries"] - 1 for d in calls)}
    if "score" in (r["small"] or [{}])[0]:
        o.update(score=round(r["small"][0]["score"], 4), small_finish=r["small"][0]["finish"])
    if text:
        o["answer"] = (r["big"] or r["small"][0])["text"]
        if r["small"]:
            o["small_answer"] = r["small"][0]["text"]
    return o


async def main_run(prompts, out, scale):
    items, out = read(prompts), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f, done = out / "cells.jsonl", set()
    if f.exists():
        good = []
        for x in f.read_text().splitlines():
            try:
                c = json.loads(x)
            except ValueError:                                                  # a line cut by a kill
                continue
            good.append(x)
            done.add((c["rep"], c["load"], c["arm"]))
        f.write_text("".join(x + "\n" for x in good))
    async with session() as s:
        for arm in ARMS:                                                        # warm-up, not used
            await pool(items[-max(1, int(200 * scale)):], lambda x: RUN[arm](s, URLS, x), 64)
        for rep in (0, 1):
            for load, n in CELLS:
                for arm in (ARMS if rep == 0 else ARMS[::-1]):
                    if (rep, load, arm) in done:
                        continue
                    todo = items[:max(1, int(n * scale))]
                    t0 = time.time()
                    rows = await pool(todo, lambda x: RUN[arm](s, URLS, x), load)
                    t1 = time.time()
                    with open(f, "a") as h:
                        h.write(json.dumps({"rep": rep, "load": load, "arm": arm, "n": len(rows), "t0": t0, "t1": t1,
                                            "rows": [slim(r, (load, arm) in KEEP_TEXT) for r in rows]}) + "\n")
                    print(f"rep {rep + 1}/2, {load} in flight, {arm}: {len(rows)} questions, {t1 - t0:.0f} s", flush=True)


async def gate(prompts, ref, out):
    items, ref, out = read(prompts), json.load(open(ref)), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    async with session() as s:
        rows = {x["qid"]: r for x, r in zip(items, await asyncio.gather(*(small_scored(s, URLS, x) for x in items)))}
    same = sum(int(serve_small(rows[q]) == ref[q]["serve"]) for q in rows)
    diff = sorted(abs(rows[q]["score"] - ref[q]["score"]) for q in rows)
    rep = {"n": len(rows), "same_decision": same / len(rows), "median_score_difference": diff[len(diff) // 2],
           "pass": len(rows) == len(ref) and same / len(rows) >= 0.90}
    (out / "gate2_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    if not rep["pass"]:
        raise SystemExit("GATE FAILED: the scores do not match Lock 4. Nothing else was sent. Stop here.")


if __name__ == "__main__":
    mode, a = sys.argv[1], sys.argv[2:]
    if mode == "gate":
        asyncio.run(gate(*a))
    elif mode == "main":
        asyncio.run(main_run(a[0], a[1], float(a[2]) if len(a) > 2 else 1.0))
    else:
        raise SystemExit(__doc__)
