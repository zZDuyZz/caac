"""L1 learning curve (design: DECISION_lc_before_run.md, hashed before any run).

Reuses the M4 harness unchanged (same configurations, same code path, same C0 check); only the subsample sizes
and the seed tag differ. Resumable: configurations already in lc_runs.partial.jsonl are not run again.

  python protocols/v3_decision/lc/lc_run.py --pools D:/caac_m4/pools_m4 --map D:/caac_m4/map_rel311.jsonl --out D:/caac_m4/lc --workers 18
"""
import argparse, json, random, sys, time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m4"))
import m4_run as M                                   # noqa: E402

SIZES = (100, 1000, 2000)
REPS = 10


def run_config(x):
    t0 = time.time()
    sub, meta, cfg, F = M._build(x)
    rf, hf = M._report(sub, meta, cfg, x["pool"])
    cid = M.config_id(x)
    res = {"config": cid, "tier": x["tier"], "n_full": len(F), "full_verdict": x["verdict"],
           "c0_sha16": hf, "c0_ok": hf == x["report_sha16"], "runs": [], "skipped_sizes": []}
    for n in SIZES:
        if n > len(F):
            res["skipped_sizes"].append(n)
            continue
        for i in range(REPS):
            rng = random.Random(M.seed_of("LC", cid, n, i))
            S = set(rng.sample(F, n))
            rs, hs = M._report([r for r in sub if r.qid in S], meta, cfg, x["pool"])
            res["runs"].append({"n": n, "rep": i, "sub": M._brief(rs, hs)})
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pools", required=True)
    ap.add_argument("--map", required=True)
    ap.add_argument("--lock", default=str(M.ROOT / "protocols" / "audit_lock_v3.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N configurations only (timing test)")
    a = ap.parse_args()
    configs = M.select(a.map)
    if a.limit:
        configs = configs[:a.limit]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    part_path = out / "lc_runs.partial.jsonl"
    done = {}
    if part_path.exists():
        for l in open(part_path, encoding="utf-8"):
            try:
                r = json.loads(l)
                done[r["config"]] = r
            except json.JSONDecodeError:
                pass                                  # a line cut by a crash is run again
    h = M.header(a, configs)
    h.update({"lc_sizes": SIZES, "lc_reps": REPS, "lc_script_sha256": M.sha256_file(__file__),
              "resumed_configs": len(done)})
    json.dump(h, open(out / "lc_header.json", "w"), indent=1, sort_keys=True)
    todo = [x for x in configs if M.config_id(x) not in done]
    print(f"LC: {len(configs)} configurations ({len(done)} already done), sizes {SIZES} x {REPS} reps, "
          f"{a.workers} workers; commit {h['commit']}", flush=True)
    t0 = time.time()
    with open(part_path, "a", encoding="utf-8") as part, \
            Pool(a.workers, initializer=M._init, initargs=(a.pools, a.lock)) as P:
        for k, r in enumerate(P.imap_unordered(run_config, todo, chunksize=1), 1):
            part.write(json.dumps(r, sort_keys=True) + "\n"); part.flush()
            done[r["config"]] = r
            if k % 50 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"  {k}/{len(todo)} configurations, {el/60:.1f} min, about {el/k*(len(todo)-k)/60:.0f} min left",
                      flush=True)
    rows = [done[M.config_id(x)] for x in configs]
    with open(out / "lc_runs.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            r = dict(r); r.pop("seconds", None)
            f.write(json.dumps(r, sort_keys=True) + "\n")
    bad = sum(not r["c0_ok"] for r in rows)
    files = ["lc_header.json", "lc_runs.jsonl"]
    with open(out / "lc_files.sha256", "w") as f:
        for fn in files:
            f.write(f"{M.sha256_file(out / fn)}  {fn}\n")
    print(f"done: {len(rows)} configurations, C0 mismatches: {bad}")


if __name__ == "__main__":
    main()
