"""Load study: the live policy and phi-4 alone at three load levels. Never reads a reference answer.
Usage: python run_load.py PROMPTS_LIVE.jsonl OUTDIR [SCALE]     (SCALE < 1 shortens every cell, for the dry run)"""
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live1"))
from live_policy import (BIG, CAP_BIG, CUT, SMALL, agree, call, greedy_request, run_big, run_policy,  # noqa: E402
                         sample_request)
from run_live1 import URLS, pool, read, session  # noqa: E402

CELLS = [(16, 500), (64, 2000), (256, 3973)]
ARMS = ["big_only", "policy", "policy_noseed"]


async def run_noseed(s, urls, item):
    t0 = time.time()
    req = sample_request(SMALL, item["prompt_small"], CUT, 0)
    del req["seed"]
    draws = list(await asyncio.gather(call(s, urls["small"], greedy_request(SMALL, item["prompt_small"], CUT)),
                                      call(s, urls["small"], req)))
    ok = agree(draws)
    big = None if ok else await call(s, urls["big"], greedy_request(BIG, item["prompt_big"], CAP_BIG))
    return {"qid": item["qid"], "served": "small" if ok else "big", "small": draws, "big": big,
            "t0": t0, "t1": time.time()}


RUN = {"big_only": run_big, "policy": run_policy, "policy_noseed": run_noseed}


def slim(r):
    calls = r["small"] + ([r["big"]] if r["big"] else [])
    return [r["qid"], int(r["served"] == "small"), sum(d["out"] for d in r["small"]), r["big"]["out"] if r["big"] else 0,
            round(r["t1"] - r["t0"], 4), sum(d["tries"] - 1 for d in calls)]


async def main(prompts, out, scale):
    items, out = read(prompts), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "cells.jsonl"
    done = set()
    if f.exists():
        good = []
        for x in f.read_text().splitlines():
            try:
                c = json.loads(x)
            except ValueError:
                continue
            good.append(x)
            done.add((c["rep"], c["load"], c["arm"]))
        f.write_text("".join(x + "\n" for x in good))
    async with session() as s:
        for arm in ARMS:                                                       # warm-up, not used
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
                                            "columns": ["qid", "served_small", "small_out", "big_out", "seconds",
                                                        "retries"],
                                            "rows": [slim(r) for r in rows]}) + "\n")
                    print(f"rep {rep + 1}/2, {load} in flight, {arm}: {len(rows)} questions, {t1 - t0:.0f} s", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0))
