"""Tables of the load study. Usage: python analyze_load.py OUTDIR RESULT.json"""
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

LAM = 14.7 / 3.8


def power(path):
    """[(unix time, watt)] from the log written by run_load.sh; empty without one."""
    if not path.exists():
        return []
    rows = []
    for r in csv.reader(open(path)):
        try:
            rows.append((float(r[0]), float(re.sub("[^0-9.]", "", r[1]))))
        except (ValueError, IndexError):
            pass
    return rows


def main(outdir, result):
    outdir = Path(outdir)
    cells = [json.loads(x) for x in open(outdir / "cells.jsonl")]
    log, rec = power(outdir / "power.csv"), {}
    for c in cells:
        sec = sorted(r[4] for r in c["rows"])
        small, big, wall = sum(r[2] for r in c["rows"]), sum(r[3] for r in c["rows"]), c["t1"] - c["t0"]
        w = [p for t, p in log if c["t0"] + 1 <= t <= c["t1"]]
        rec[c["rep"], c["load"], c["arm"]] = {
            "n": c["n"], "wall_seconds": wall, "small_tokens": small, "big_tokens": big,
            "served_by_small": sum(r[1] for r in c["rows"]) / c["n"],
            "kilojoule": st.mean(w) * wall / 1000 if w else None, "retries": sum(r[5] for r in c["rows"]),
            "latency_mean": st.mean(sec), "latency_p50": sec[(len(sec) - 1) // 2],
            "latency_p95": sec[max(0, -(-95 * len(sec) // 100) - 1)]}
    out = []
    for (rep, load, arm), r in sorted(rec.items()):
        b = rec.get((rep, load, "big_only"))
        if b and arm != "big_only":
            per_big = b["wall_seconds"] / b["big_tokens"]
            left = r["wall_seconds"] - per_big * r["big_tokens"]
            r["saving_wall_time"] = 1 - r["wall_seconds"] / b["wall_seconds"]
            r["saving_params"] = 1 - (r["small_tokens"] / LAM + r["big_tokens"]) / b["big_tokens"]
            r["saving_energy"] = 1 - r["kilojoule"] / b["kilojoule"] if r["kilojoule"] and b["kilojoule"] else None
            r["implied_token_time_ratio"] = per_big * r["small_tokens"] / left if left > 0 else None
        out.append({"rep": rep, "load": load, "arm": arm, **r})
    json.dump({"cells": out, "complete": len(out) == 18}, open(result, "w"), indent=1)
    f = lambda x, p=1: "     -" if x is None else f"{x:6.{p}f}"                      # noqa: E731
    print("rep load arm            n   wall s  served  save% time  params  energy  ratio  p50 s  p95 s")
    for r in out:
        pc = [None if r.get(k) is None else 100 * r[k] for k in ("saving_wall_time", "saving_params", "saving_energy")]
        print(f"{r['rep'] + 1:3d} {r['load']:4d} {r['arm']:13s} {r['n']:5d} {f(r['wall_seconds'])}  "
              f"{f(100 * r['served_by_small'])}     {f(pc[0])}  {f(pc[1])}  {f(pc[2])} {f(r.get('implied_token_time_ratio'), 2)}"
              f" {f(r['latency_p50'], 2)} {f(r['latency_p95'], 2)}")
    if len(out) != 18:
        print(f"NOT COMPLETE: {len(out)} of 18 cells")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
