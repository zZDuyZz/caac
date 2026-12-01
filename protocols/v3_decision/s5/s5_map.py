"""S5: regenerate the cross-source map (relative claim) with the code and lock of the current commit.
Usage: python s5_map.py REPO_DIR POOLS_DIR LOCK_JSON OUT_DIR WORKERS OLD_MAP_JSONL
Splits the pools over WORKERS processes (python -m caac.pool_v1.crossmap --pool ...), merges the parts exactly
as crossmap does (same sort, same summary), and compares every configuration with OLD_MAP_JSONL: the verdicts must
be identical; only the R4 fields may change."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path

REPO, POOLS, LOCK, OUT, W, OLD = sys.argv[1:7]
W = int(W)
sys.path.insert(0, str(Path(REPO) / "src"))
from caac.pool_v1.crossmap import DEFAULT_TIERS, list_configs, summarize          # noqa: E402
from caac.pool_v1.lock import load_lock, lock_hash                  # noqa: E402

out = Path(OUT)
out.mkdir(parents=True, exist_ok=True)
pools = sorted(p.name for p in Path(POOLS).iterdir() if (p / "meta.json").exists())
cnt = {p: len(list_configs(POOLS, LOCK, only_pools=[p], tiers=DEFAULT_TIERS)) for p in pools}
total = sum(cnt.values())
print(f"{len(pools)} pools, {total} configurations, lock {lock_hash(LOCK)[:12]} ({load_lock(LOCK)['status']})", flush=True)
groups = [[] for _ in range(W)]
load = [0] * W
for p in sorted(pools, key=lambda q: -cnt[q]):
    k = load.index(min(load))
    groups[k].append(p)
    load[k] += cnt[p]
env = dict(os.environ, PYTHONPATH=str(Path(REPO) / "src"), PYTHONIOENCODING="utf-8")
procs = []
for k, g in enumerate(groups):
    if not g:
        continue
    part = out / f"part{k}"
    if (part / "map.jsonl").exists():
        print(f"part{k}: already done, kept", flush=True)
        continue
    cmd = [sys.executable, "-m", "caac.pool_v1.crossmap", POOLS, "--lock", LOCK, "--out", str(part), "--claim", "relative"]
    for p in g:
        cmd += ["--pool", p]
    log = open(out / f"part{k}.log", "w", encoding="utf-8")
    procs.append((k, g, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)))
t0 = time.time()
while any(pr.poll() is None for _, _, pr in procs):
    time.sleep(30)
    done = sum(open(out / f"part{k}.log", encoding="utf-8").read().count(": done") for k, _, _ in procs)
    print(f"{done}/{len(pools)} pools done, {(time.time() - t0) / 60:.1f} min", flush=True)
bad = [k for k, _, pr in procs if pr.returncode != 0]
if bad:
    sys.exit(f"STOP: parts failed: {bad} (see part*.log)")
lines = []
for k in range(W):
    f = out / f"part{k}" / "map.jsonl"
    if f.exists():
        lines += [json.loads(l) for l in open(f, encoding="utf-8")]
lines.sort(key=lambda x: (x["source"], x["benchmark"], x["tier"], x["small"], x["big"], x["measure"]))
with open(out / "map.jsonl", "w", encoding="utf-8", newline="\n") as f:
    for x in lines:
        f.write(json.dumps(x, sort_keys=True, ensure_ascii=False) + "\n")
L = load_lock(LOCK)
summ = summarize(lines, L, lock_hash(LOCK))
summ["claim"] = "relative"
summ["eps"] = L["audit"]["eps"]
(out / "summary.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
key = lambda r: (r["pool"], r["small"], r["big"], r["measure"])
old = {key(r): r for r in map(json.loads, open(OLD, encoding="utf-8"))}
dv = r4 = miss = 0
for r in lines:
    o = old.get(key(r))
    if o is None:
        miss += 1
        continue
    if (o["verdict"], o["chosen"], o["naive_go"], o["tier"]) != (r["verdict"], r["chosen"], r["naive_go"], r["tier"]):
        dv += 1
    if (o["questions_needed"], o["reachable"]) != (r["questions_needed"], r["reachable"]):
        r4 += 1
print(f"configurations {len(lines)} (old map {len(old)}); not in old map {miss}; verdict differences {dv}; R4 differences {r4}", flush=True)
print("RESULT:", "OK, verdicts identical" if dv == 0 and miss == 0 and len(lines) == len(old) else "STOP: send this screen")
for name in ("map.jsonl", "summary.json"):
    print(hashlib.sha256((out / name).read_bytes()).hexdigest().upper(), name)
