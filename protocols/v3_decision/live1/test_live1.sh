#!/usr/bin/env bash
# CPU dry run: the live system answers the 2,000 Lock 4 questions with the stored Lock 4 generations behind two mock
# servers (every 97th request fails once). The analysis must give back the audited replay: 96 and 87 errors.
# Usage: bash test_live1.sh LOCK4_OUT_DIR [WORKDIR]     (from the repository root)
set -euo pipefail
L4=$1; W=${2:-$(mktemp -d)}; H=protocols/v3_decision/live1
export PYTHONPATH=src:.:$H
python3 - "$L4" "$W" "$H" <<'P'
import gzip, json, sys
from pathlib import Path
from live_policy import BIG, SMALL
from prepare_live1 import items
l4, w, h = map(Path, sys.argv[1:])
class Tok:                                   # stands in for the two tokenizers
    bos_token = None
    def apply_chat_template(self, m, **k): return m[0]["content"]
store, gold, order = {}, {}, []
for m, name in (("qs", SMALL), ("qb", BIG)):
    text = {}
    for l in gzip.open(l4 / f"gsm8k_train_{m}.text.jsonl.gz", "rt"):
        r = json.loads(l); text[r["query_id"]] = r
    for l in gzip.open(l4 / f"gsm8k_train_{m}.jsonl.gz", "rt"):
        r = json.loads(l); q = r["query_id"]; gold[q] = r["gold"]
        p = next(items([{"id": q, "question": q}], Tok(), Tok()))
        if m == "qs":
            order.append(p); assert p["seed"] == r["samples"][0]["seed"], "seed recipe differs from Lock 4"
        for kind, c, t in (("greedy", r["greedy"], text[q]["greedy_text"]), ("sample", r["samples"][0], text[q]["sample_texts"][0])):
            store[f"{name}|{p['prompt_small']}|{kind}"] = {"text": t, "out": c["decode_tokens"], "in": r["prompt_tokens"], "finish": c["finish_reason"]}
json.dump(store, open(w / "store.json", "w")); json.dump(gold, open(w / "gold.json", "w"))
gate = {x.strip() for x in open(h / "qids_gate_lock4_200.txt")}
for name, sel in (("live", order), ("gate", [p for p in order if p["qid"] in gate])):
    (w / f"prompts_{name}.jsonl").write_text("".join(json.dumps(p) + "\n" for p in sel))
(w / "qids.txt").write_text("\n".join(p["qid"] for p in order) + "\n")
P
export URL_SMALL=http://127.0.0.1:18001 URL_BIG=http://127.0.0.1:18002
python3 $H/mock_server.py "$W/store.json" 18001 97 & A=$!
python3 $H/mock_server.py "$W/store.json" 18002 97 & B=$!
trap 'kill $A $B 2>/dev/null || true' EXIT
for i in $(seq 60); do curl -sf $URL_SMALL/health >/dev/null && curl -sf $URL_BIG/health >/dev/null && break; sleep 0.5; done
python3 $H/run_live1.py gate "$W/prompts_gate.jsonl" $H/gate_ref.json "$W/out"
timeout -s KILL 6 python3 $H/run_live1.py main "$W/prompts_live.jsonl" "$W/out" || echo "(killed on purpose, resuming)"
wc -l "$W"/out/*.jsonl
python3 $H/run_live1.py main "$W/prompts_live.jsonl" "$W/out"
python3 $H/run_live1.py latency "$W/prompts_gate.jsonl" "$W/out"
python3 $H/analyze_live1.py "$W/out" "$W/qids.txt" "$W/result.json" "$W/gold.json" > /dev/null
python3 - "$W/result.json" <<'P'
import json, sys
r = json.load(open(sys.argv[1]))
print({k: r[k] for k in ("n", "errors_policy", "errors_big_only", "served_by_small", "saving_tokens_params", "retried_requests", "gpu_time")})
assert (r["errors_policy"], r["errors_big_only"]) == (96, 87) and abs(r["served_by_small"] - 0.8685) < 1e-9
assert abs(r["saving_tokens_params"] - 0.382620) < 1e-6 and r["tests"][0]["verdict"] == "GO"
print("DRY RUN OK: the live system reproduces the audited replay")
P
