"""Drive the two servers. Never reads a reference answer.

  python run_live1.py gate    PROMPTS_GATE.jsonl  gate_ref.json  OUTDIR
  python run_live1.py main    PROMPTS_LIVE.jsonl  OUTDIR
  python run_live1.py latency PROMPTS_GATE.jsonl  OUTDIR

main: the questions, in file order, are cut into 4 blocks. Each block is answered by both arms, 64
questions in flight, one arm at a time, in the order policy/big, big/policy, policy/big, big/policy.
Finished questions are appended to OUTDIR/{policy,big_only}.jsonl, so a rerun continues where it stopped;
a block that was interrupted is marked and its wall time is not used.
"""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

import aiohttp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from live_policy import ARMS, BIG, CAP_BIG, CUT, SMALL, answer_of, call, greedy_request, sample_request  # noqa: E402

URLS = {"small": os.environ.get("URL_SMALL", "http://127.0.0.1:8001"),
        "big": os.environ.get("URL_BIG", "http://127.0.0.1:8002")}
IN_FLIGHT, N_BLOCKS = 64, 4


def read(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def read_done(p: Path) -> set:
    """Question ids already recorded; a last line cut by a kill is dropped."""
    if not p.exists():
        return set()
    good = []
    for line in p.read_text().splitlines():
        try:
            json.loads(line)
            good.append(line)
        except ValueError:
            pass
    p.write_text("".join(x + "\n" for x in good))
    return {json.loads(x)["qid"] for x in good}


def session():
    return aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800),
                                 connector=aiohttp.TCPConnector(limit=0))


async def pool(items, fn, width, sink=None):
    out, it = [], iter(items)

    async def worker():
        for x in it:
            r = await fn(x)
            out.append(r)
            if sink:
                sink(r)
    await asyncio.gather(*(worker() for _ in range(width)))
    return out


async def main_run(prompts, outdir: Path):
    items = read(prompts)
    outdir.mkdir(parents=True, exist_ok=True)
    size = -(-len(items) // N_BLOCKS)
    async with session() as s:
        for b in range(N_BLOCKS):
            block = items[b * size:(b + 1) * size]
            for arm in (("policy", "big_only") if b % 2 == 0 else ("big_only", "policy")):
                path = outdir / f"{arm}.jsonl"
                done = read_done(path)
                todo = [x for x in block if x["qid"] not in done]
                if not todo:
                    continue
                with open(path, "a") as f:
                    def sink(r):
                        f.write(json.dumps({"block": b, **r}) + "\n")
                        f.flush()
                    t0 = time.time()
                    await pool(todo, lambda x: ARMS[arm](s, URLS, x), IN_FLIGHT, sink)
                    t1 = time.time()
                with open(outdir / "timing.jsonl", "a") as f:
                    f.write(json.dumps({"block": b, "arm": arm, "n": len(todo), "t0": t0, "t1": t1,
                                        "seconds": round(t1 - t0, 3), "complete": len(todo) == len(block)}) + "\n")
                print(f"block {b + 1}/{N_BLOCKS} {arm}: {len(todo)} questions, {t1 - t0:.0f} s", flush=True)


async def gate(prompts, ref, outdir: Path):
    """Regenerate 200 Lock 4 questions through the servers and compare with the stored Lock 4 answers."""
    items, ref = read(prompts), json.load(open(ref))
    outdir.mkdir(parents=True, exist_ok=True)

    async def one(x):
        g, sm, b = await asyncio.gather(
            call(s, URLS["small"], greedy_request(SMALL, x["prompt_small"], CUT)),
            call(s, URLS["small"], sample_request(SMALL, x["prompt_small"], CUT, x["seed"])),
            call(s, URLS["big"], greedy_request(BIG, x["prompt_big"], CAP_BIG)))
        return {"qid": x["qid"], "small_greedy": g, "small_sample": sm, "big_greedy": b}
    async with session() as s:
        rows = await pool(items, one, IN_FLIGHT)
    with open(outdir / "gate.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    from caac.eval.grade import answer_clusters
    lim = ref["limits"]
    rep, ok = {"n": len(rows)}, True
    for part in ("small_greedy", "small_sample", "big_greedy"):
        same = sum(1 for r in rows
                   if (c := answer_clusters([answer_of(r[part]["text"])[0], ref["rows"][r["qid"]][part]["answer"]]))
                   and c[0] is not None and c[0] == c[1])
        ratio = sum(r[part]["out"] for r in rows) / sum(ref["rows"][r["qid"]][part]["tokens"] for r in rows)
        prm = sum(r[part]["in"] != ref["rows"][r["qid"]][part]["prompt_tokens"] for r in rows)
        good = prm == 0 and lim["token_ratio"][0] <= ratio <= lim["token_ratio"][1] \
            and same / len(rows) >= lim["same_answer"][part]
        ok &= good
        rep[part] = {"same_answer": round(same / len(rows), 4), "token_ratio": round(ratio, 4),
                     "prompt_length_differs": prm, "pass": good}
    rep["pass"] = ok
    (outdir / "gate_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps(rep, indent=1))
    if not ok:
        raise SystemExit("GATE FAILED: the servers do not reproduce Lock 4. No live question was sent. Stop here.")


async def latency(prompts, outdir: Path):
    """One question at a time, 100 Lock 4 questions, both arms alternating: response time without load."""
    items = read(prompts)[:100]
    async with session() as s:
        with open(outdir / "latency.jsonl", "w") as f:
            for i, x in enumerate(items):
                for arm in (("policy", "big_only") if i % 2 == 0 else ("big_only", "policy")):
                    r = await ARMS[arm](s, URLS, x)
                    f.write(json.dumps({"arm": arm, "qid": r["qid"], "served": r["served"],
                                        "seconds": r["t1"] - r["t0"]}) + "\n")


if __name__ == "__main__":
    mode, a = sys.argv[1], sys.argv[2:]
    if mode == "gate":
        asyncio.run(gate(a[0], a[1], Path(a[2])))
    elif mode == "main":
        asyncio.run(main_run(a[0], Path(a[1])))
    elif mode == "latency":
        asyncio.run(latency(a[0], Path(a[1])))
    else:
        raise SystemExit(__doc__)
