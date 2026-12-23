"""CPU stand-in for the two servers of live run 2 (tests only). Answers from stored generations after a delay per token.
Usage: python mock_server2.py STORE.json PORT SECONDS_PER_TOKEN [FAIL_EVERY]"""
import asyncio
import json
import sys

from aiohttp import web

store, port, per = json.load(open(sys.argv[1])), int(sys.argv[2]), float(sys.argv[3])
fail_every, seen = int(sys.argv[4]) if len(sys.argv) > 4 else 0, {"n": 0}


async def completions(req):
    b = await req.json()
    seen["n"] += 1
    if fail_every and seen["n"] % fail_every == 0:
        return web.json_response({"error": "mock failure"}, status=500)
    r = store[f"{b['model']}|{b['prompt']}|{'greedy' if b['temperature'] == 0 else 'sample'}"]
    n = min(r["out"], b["max_tokens"])
    await asyncio.sleep(per * n)
    c = {"text": r["text"], "finish_reason": "length" if r["out"] > b["max_tokens"] else r["finish"]}
    if "logprobs" in b:
        c["logprobs"] = {"token_logprobs": [r["score"] / n] * n}
    return web.json_response({"choices": [c], "usage": {"completion_tokens": n, "prompt_tokens": r["in"]}})


async def health(_):
    return web.Response()

app = web.Application()
app.router.add_post("/v1/completions", completions)
app.router.add_get("/health", health)
web.run_app(app, host="127.0.0.1", port=port, print=None)
