"""Descriptive numbers of live run 1, written after the run (post hoc, no test): what a token cost in measured time.
Usage: python describe_live1.py [RESULTS_DIR]     writes RESULTS_DIR/live1_descriptive.json"""
import csv
import datetime as dt
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

LAM = 14.7 / 3.8
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
arm = {a: [json.loads(x) for x in gzip.open(D / f"{a}.jsonl.gz", "rt")] for a in ("policy", "big_only")}
blocks = [json.loads(x) for x in open(D / "timing.jsonl")]
small = sum(d["out"] for r in arm["policy"] for d in r["small"])
esc = sum(r["big"]["out"] for r in arm["policy"] if r["big"])
big = sum(r["big"]["out"] for r in arm["big_only"])
wall = {a: sum(b["seconds"] for b in blocks if b["arm"] == a) for a in arm}
per_big = wall["big_only"] / big                                   # seconds per phi-4 token at this load
per_small = (wall["policy"] - per_big * esc) / small                # what is left of the policy's time

rows = [r for r in csv.reader(open(D / "gpu_log.csv"))][1:]
log = [(dt.datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp(),
        float(re.sub("[^0-9.]", "", r[2]))) for r in rows if len(r) == 4]
shift = 3600 * round((blocks[0]["t0"] - log[0][0]) / 3600)            # the log is in the machine's local time
kj = {a: 0.0 for a in arm}
for b in blocks:
    w = [p for t, p in log if b["t0"] + 1 <= t + shift <= b["t1"]]
    kj[b["arm"]] += st.mean(w) * b["seconds"] / 1000
out = {"small_tokens": small, "big_tokens_policy": esc, "big_tokens_big_only": big,
       "params_ratio": LAM, "measured_token_time_ratio": per_big / per_small,
       "break_even_ratio": small / (big - esc), "ratio_needed_for_20_percent": small / (0.8 * big - esc),
       "energy_kj": kj, "energy_saving": 1 - kj["policy"] / kj["big_only"],
       "gpu_time_saving": 1 - wall["policy"] / wall["big_only"]}
(D / "live1_descriptive.json").write_text(json.dumps(out, indent=1) + "\n")
print(json.dumps(out, indent=1))
