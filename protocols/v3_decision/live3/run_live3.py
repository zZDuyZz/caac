"""The policy of live run 2, with the two models one after the other instead of together. Never reads a reference answer.
  python run_live3.py PROMPTS_LIVE.jsonl OUTDIR [SCALE]
staged: the small model answers every question; when it is done, phi-4 answers the ones that were not served.
big_only: phi-4 answers every question. Both at 256 in flight, three repetitions, the order of the arms alternates."""
import asyncio
import json
import sys
import time
from pathlib import Path

H = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(H / "live1"), str(H / "live2")]
from live_policy import BIG, CAP_BIG, call, greedy_request  # noqa: E402
from run_live1 import URLS, pool, read, session  # noqa: E402
from run_live2 import RUN, serve_small, small_scored  # noqa: E402

LOAD, REPS = 256, 3


async def big(s, x):
    return x["qid"], await call(s, URLS["big"], greedy_request(BIG, x["prompt_big"], CAP_BIG))


async def small(s, x):
    return x["qid"], await small_scored(s, URLS, x)


async def staged(s, items):
    t0 = time.time()
    S = dict(await pool(items, lambda x: small(s, x), LOAD))
    t1 = time.time()
    B = dict(await pool([x for x in items if not serve_small(S[x["qid"]])], lambda x: big(s, x), LOAD))
    t2 = time.time()
    rows = [{"qid": q, "served_small": int(q not in B), "small_out": S[q]["out"], "big_out": B[q]["out"] if q in B else 0,
             "answer": (B.get(q) or S[q])["text"], "score": round(S[q]["score"], 4)} for q in S]
    return {"t": [t0, t1, t2], "rows": rows}


async def big_only(s, items):
    t0 = time.time()
    B = dict(await pool(items, lambda x: big(s, x), LOAD))
    return {"t": [t0, time.time()], "rows": [{"qid": q, "served_small": 0, "small_out": 0, "big_out": b["out"], "answer": b["text"]} for q, b in B.items()]}


async def main(prompts, out, scale=1.0):
    items, out = read(prompts), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    f, done = out / "cells.jsonl", set()
    if f.exists():
        good = []
        for x in f.read_text().splitlines():
            try:
                c = json.loads(x)
            except ValueError:
                continue
            good.append(x)
            done.add((c["rep"], c["arm"]))
        f.write_text("".join(x + "\n" for x in good))
    items = items[:max(1, int(len(items) * scale))]
    async with session() as s:
        for arm in ("big_only", "one_answer"):                                  # warm-up, not used
            await pool(items[-200:], lambda x: RUN[arm](s, URLS, x), 64)
        for rep in range(REPS):
            for arm in (("big_only", "staged") if rep % 2 == 0 else ("staged", "big_only")):
                if (rep, arm) in done:
                    continue
                c = await {"staged": staged, "big_only": big_only}[arm](s, items)
                with open(f, "a") as h:
                    h.write(json.dumps({"rep": rep, "arm": arm, **c}) + "\n")
                print(f"rep {rep + 1}/{REPS}, {arm}: {[round(b - a, 1) for a, b in zip(c['t'], c['t'][1:])]} s", flush=True)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0))
