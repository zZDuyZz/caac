"""CPU stand-in for the two vLLM servers: answers /v1/completions from stored generations (tests only).
Usage: python mock_server.py STORE.json PORT [FAIL_EVERY]
STORE maps "model|prompt|greedy" or "model|prompt|sample" to {"text", "out", "in", "finish"}."""
import json
import sys

from aiohttp import web

store, port = json.load(open(sys.argv[1])), int(sys.argv[2])
fail_every = int(sys.argv[3]) if len(sys.argv) > 3 else 0
seen = {"n": 0}


async def completions(req):
    b = await req.json()
    seen["n"] += 1
    if fail_every and seen["n"] % fail_every == 0:
        return web.json_response({"error": "mock failure"}, status=500)
    r = store[f"{b['model']}|{b['prompt']}|{'greedy' if b['temperature'] == 0 else 'sample'}"]
    cut = r["out"] > b["max_tokens"]
    return web.json_response({"choices": [{"text": r["text"], "finish_reason": "length" if cut else r["finish"]}],
                              "usage": {"completion_tokens": min(r["out"], b["max_tokens"]), "prompt_tokens": r["in"]}})


async def health(_):
    return web.Response()

app = web.Application()
app.router.add_post("/v1/completions", completions)
app.router.add_get("/health", health)
web.run_app(app, host="127.0.0.1", port=port, print=None)
