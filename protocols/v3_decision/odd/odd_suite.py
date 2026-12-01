"""ODD: odd inputs (design: DECISION_odd_before_run.md, hashed before the run).
Usage: python odd_suite.py REPO_ROOT REAL_POOLS_DIR MAP_JSONL OUT_DIR [WORKERS]
Part A: does the pool reader/validator accept or reject odd input as declared?
Part B: synthetic pools with known truth, official audit path; crashes, false GO, power.
Part C: metamorphic changes of real configurations (order, ids, cost unit, extra model, duplicated questions).
Expectations are in EXPECT_A / EXPECT_B / EXPECT_C below; nothing is changed after the run."""
import copy, csv, dataclasses, hashlib, io, json, math, os, random, shutil, sys, tempfile, time, traceback
from multiprocessing import Pool
from pathlib import Path

ROOT, REAL, MAP, OUT = sys.argv[1:5]
WORKERS = int(sys.argv[5]) if len(sys.argv) > 5 else 2
sys.path.insert(0, f"{ROOT}/src")
sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
from caac.pool_v1.config import config_from_dict                                  # noqa: E402
from caac.pool_v1.crossmap import common_questions, measures_for, pairs_for, policy_grid  # noqa: E402
from caac.pool_v1.io import load_pool_v1, read_rows, write_rows                    # noqa: E402
from caac.pool_v1.lock import lock_hash, load_lock                                 # noqa: E402
from caac.pool_v1.report import dumps, make_report                                 # noqa: E402
from caac.pool_v1.schema import Meta, Row                                                # noqa: E402
from caac.pool_v1.validate import validate                                         # noqa: E402

LOCK = f"{ROOT}/protocols/audit_lock_v3.json"
L = load_lock(LOCK)
SMALL, BIG = "Qwen3-8B", "qwen3-235b-a22b-2507"
EPS, S, DELTA = 0.02, 0.20, 0.10
R_REPS = int(os.environ.get("ODD_REPS", "100"))

# --------------------------------------------------------------------------- declared expectations
# A: case -> ("ok") accepted, or error code that must appear, or ("handled") not ok / clean exception, no traceback
EXPECT_A = {
    "A01_empty_rows": "handled", "A02_duplicate_row": "E_DUP", "A03_negative_cost": "E_NEG",
    "A04_correct_maybe": "E_PARSE", "A05_correct_as_true_1_1.0_yes": "ok", "A06_unicode_whitespace_long_qids": "ok",
    "A07_meta_missing": "E_META", "A08_unequal_draws": "ok", "A09_split_leak": "E_LEAK",
    "A10_csv_equals_jsonl": "ok", "A11_unknown_extra_field": "ok", "A12_missing_required_field": "E_PARSE",
    "A13_bad_split_value": "E_SPLIT", "A14_float_draw": "E_PARSE", "A15_model_only_one_question": "ok",
}
# B: case -> dict(kind="never_go" | "go_rate_min" | "no_exception" , value)
EXPECT_B = {
    "B01_feasible_clear": ("go_rate_min", 0.5), "B02_all_correct": ("go_rate_min", 0.5),
    "B03_all_wrong": ("no_exception", None), "B04_small_always_wrong": ("never_go", DELTA),
    "B05_same_cost_no_saving": ("never_go", DELTA), "B06_small_costs_zero": ("no_exception", None),
    "B07_heavy_tail_cost": ("no_exception", None), "B07b_heavy_tail_within_caps": ("no_exception", None),
    "B08_constant_cost": ("go_rate_min", 0.5),
    "B09_big_worse_than_small": ("go_rate_min", 0.5), "B10_clearly_infeasible_gap": ("never_go", DELTA),
    "B11_n_30": ("no_exception", None), "B12_n_100": ("no_exception", None),
    "B13_unequal_draws": ("go_rate_min", 0.5), "B14_all_truncated": ("no_exception", None),
    "B15_one_group_per_question": ("no_exception", None), "B16_partial_overlap_70pct": ("go_rate_min", 0.5),
    "B17_missing_cost_usd": ("no_exception", None), "B18_missing_in_tokens": ("no_exception", None),
}
# C: transformation -> expectation
EXPECT_C = {"C1_shuffle_rows": "report hash identical", "C2_rename_qids": "verdict and R4 numbers identical",
            "C3_cost_x1000": "verdict and R4 numbers identical", "C4_extra_model": "verdict and R4 numbers identical",
            "C5_duplicate_questions": "descriptive (independence is assumed; reported, not judged)"}


# --------------------------------------------------------------------------- helpers
def sha16(rep):
    return hashlib.sha256(dumps(rep).encode("utf-8")).hexdigest()[:16]


def meta_dict(models_caps, usd=True):
    return {"format": "caac-pool", "version": "1", "source": {"name": "odd", "url": "none", "version_or_sha": "odd"},
            "grader": {"kind": "other", "name": "synthetic"}, "answer_equivalence": "none", "answer_keys": False,
            "caps": models_caps, "prices": {}, "notes": "ODD synthetic pool"}


def to_meta(d):
    return Meta(source=d["source"], grader=d["grader"], answer_equivalence=d["answer_equivalence"], caps=d.get("caps", {}),
                prices=d.get("prices", {}), notes=d.get("notes", ""), answer_keys=bool(d.get("answer_keys", False)),
                format=d.get("format", ""), version=str(d.get("version", "")))


def write_pool(d, rows, meta):
    d = Path(d); d.mkdir(parents=True, exist_ok=True)
    write_rows(rows, d / "rows.jsonl.gz")
    json.dump(meta, open(d / "meta.json", "w"), indent=1, sort_keys=True)


def audit_pool(pool_name, rows, meta):
    """The official path of crossmap.run for the declared pair; returns {measure: brief}. Exceptions propagate."""
    out = {}
    pairs = [p for p in pairs_for(pool_name, rows, L) if p["small"] == SMALL and p["big"] == BIG]
    if not pairs:
        return {"_not_audited": "pair below n_min or missing"}
    pair = pairs[0]
    q = common_questions(rows, SMALL, BIG)
    sub = [r for r in rows if r.model in (SMALL, BIG) and r.qid in q]
    grid = policy_grid(sub, meta, pair, L)
    a = L["audit"]
    for ms in measures_for(pool_name, sub, meta, pair, L):
        cfg = config_from_dict({"small": SMALL, "big": BIG, "alpha": a["alpha"], "delta": a["delta"], "s": a["s"],
                                "salt": a["salt"], "cost_test": a["cost_test"], "cost": ms["cost"], "policies": grid,
                                "design": a["design"], "claim": "relative", "eps": a["eps"]})
        rep = make_report(sub, meta, cfg, input_info={"pool": pool_name, "lock": lock_hash(LOCK), "lock_status": L["status"]})
        v = rep["R1_verdict"]
        cs = v.get("certified_saving") or {}
        act = v.get("action") or {}
        out[ms["name"]] = {"verdict": v["verdict"], "chosen": v.get("chosen"), "S_star": cs.get("value"),
                           "Q": act.get("questions_needed"), "type": act.get("type"), "sha16": sha16(rep)}
    return out


# --------------------------------------------------------------------------- Part A
def mk_rows(n=300, seed=1, draws=1, **kw):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        u = rng.random()
        for m, p, ot, cu in ((SMALL, 0.8, 300, 1e-7), (BIG, 0.8, 1000, 5e-6)):
            for d in range(draws):
                rows.append(Row(qid=f"q{i}", model=m, draw=d, correct=u < p, out_tokens=ot + rng.randint(0, 50),
                                in_tokens=100, finish="stop", cost_usd=None))
    for r in rows:
        r.cost_usd = (r.out_tokens + r.in_tokens) * (1e-7 if r.model == SMALL else 5e-6)
    return rows


def part_a(tmp):
    res = {}
    caps = {SMALL: 8192, BIG: 32768}
    base_meta_d = meta_dict(caps)
    base_meta = to_meta(base_meta_d)

    def run(name, rows, meta=base_meta, rerr=(), merr=(), raw=None):
        d = Path(tmp) / name
        try:
            if raw is not None:
                d.mkdir(parents=True, exist_ok=True)
                for fn, data in raw.items():
                    (d / fn).write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
                rows, rerr, meta_, merr = load_pool_v1(d)
                meta = meta_
            rep = validate(rows, meta, row_errors=rerr, meta_errors=merr, design="v3")
            codes = sorted({i.code for i in rep.issues if i.severity == "error"})
            res[name] = {"ok": rep.ok, "error_codes": codes}
        except Exception as e:                                       # noqa: BLE001
            res[name] = {"exception": f"{type(e).__name__}: {e}", "traceback_unhandled": True}

    base = mk_rows()
    run("A01_empty_rows", [])
    run("A02_duplicate_row", base + [copy.copy(base[0])])
    neg = copy.deepcopy(base); neg[3].cost_usd = -1.0
    run("A03_negative_cost", neg)

    def jl(rows, tweak=None):
        buf = io.StringIO()
        for r in rows:
            d = {k: v for k, v in dataclasses.asdict(r).items() if v is not None and v != []}
            if tweak:
                tweak(d)
            buf.write(json.dumps(d, ensure_ascii=False) + "\n")
        return buf.getvalue()
    mj = json.dumps(base_meta_d)
    run("A04_correct_maybe", None, raw={"rows.jsonl": jl(base[:50], lambda d: d.update(correct="maybe")) + jl(base[50:]), "meta.json": mj})
    vals = [True, 1, 1.0, "yes", "true", "1", "True", False, 0, "no"]
    cnt = {"i": 0}

    def t5(d):
        d["correct"] = vals[cnt["i"] % len(vals)] if d["correct"] is True else d["correct"]; cnt["i"] += 1
    run("A05_correct_as_true_1_1.0_yes", None, raw={"rows.jsonl": jl(base, t5), "meta.json": mj})
    odd = copy.deepcopy(base)
    names = ["  é☃ ", "q" * 400, "a b\tc", "日本語/路径", "x,y;z", "q\"quote"]
    for r in odd:
        k = int(r.qid[1:]) % len(names)
        r.qid = names[k] + r.qid
    run("A06_unicode_whitespace_long_qids", odd)
    run("A07_meta_missing", None, raw={"rows.jsonl": jl(base)})
    uneq = [r for r in base if not (r.model == BIG and int(r.qid[1:]) % 3 == 0)]
    uneq += [Row(qid=f"q{i}", model=SMALL, draw=1, correct=True, out_tokens=100, in_tokens=100, finish="stop", cost_usd=1e-5) for i in range(0, 300, 2)]
    run("A08_unequal_draws", uneq)
    lk = copy.deepcopy(base); lk[0].split = "train"; lk[1].split = "calib"; lk[1].qid = lk[0].qid
    lk[1].model = lk[0].model; lk[1].draw = 1
    run("A09_split_leak", lk)
    buf = io.StringIO(); w = csv.writer(buf)
    w.writerow(["qid", "model", "draw", "correct", "out_tokens", "in_tokens", "finish", "cost_usd"])
    for r in base:
        w.writerow([r.qid, r.model, r.draw, int(r.correct), r.out_tokens, r.in_tokens, r.finish, r.cost_usd])
    run("A10_csv_equals_jsonl", None, raw={"rows.csv": buf.getvalue(), "meta.json": mj})
    run("A11_unknown_extra_field", None, raw={"rows.jsonl": jl(base, lambda d: d.update(mystery=5)), "meta.json": mj})
    run("A12_missing_required_field", None, raw={"rows.jsonl": jl(base[:10], lambda d: d.pop("qid")) + jl(base[10:]), "meta.json": mj})
    bs = copy.deepcopy(base); bs[0].split = "validation"
    run("A13_bad_split_value", bs)
    run("A14_float_draw", None, raw={"rows.jsonl": jl(base[:5], lambda d: d.update(draw=0.5)) + jl(base[5:]), "meta.json": mj})
    one = base + [Row(qid="q0", model="lonely", draw=0, correct=True, out_tokens=10, in_tokens=10, finish="stop", cost_usd=1e-6)]
    run("A15_model_only_one_question", one)
    # equality checks among variants (verdict of the same data in different encodings)
    eq = {}
    try:
        rows_a = base
        rows_b = read_rows(Path(tmp) / "A10_csv_equals_jsonl" / "rows.csv")[0]
        pa = audit_pool("lrb_odd", rows_a, base_meta); pb = audit_pool("lrb_odd", rows_b, base_meta)
        eq["A10_csv_equals_jsonl"] = {"jsonl": {k: v["verdict"] for k, v in pa.items()}, "csv": {k: v["verdict"] for k, v in pb.items()},
                                      "same_report_hash": {k: pa[k]["sha16"] == pb[k]["sha16"] for k in pa if k in pb}}
        rows_c = copy.deepcopy(base)
        for r, nm in zip(rows_c, [None] * len(rows_c)):
            pass
        rows_c = []
        for r in odd:
            rows_c.append(r)
        pc = audit_pool("lrb_odd", rows_c, base_meta)
        eq["A06_unicode_qids_vs_plain"] = {"plain": {k: v["verdict"] for k, v in pa.items()}, "odd": {k: v["verdict"] for k, v in pc.items()},
                                           "same_report_hash": {k: pa[k]["sha16"] == pc[k]["sha16"] for k in pa if k in pc}}
    except Exception as e:                                           # noqa: BLE001
        eq["error"] = f"{type(e).__name__}: {e}"
    return res, eq


def judge_a(res):
    out = {}
    for k, want in EXPECT_A.items():
        r = res[k]
        if "exception" in r:
            ok = want == "handled" and r["exception"].split(":")[0] in ("ValueError",)
            out[k] = {"expected": want, "got": r, "pass": ok}
            continue
        if want == "ok":
            ok = r["ok"]
        elif want == "handled":
            ok = not r["ok"]
        else:
            ok = want in r["error_codes"]
        out[k] = {"expected": want, "got": r, "pass": bool(ok)}
    return out


# --------------------------------------------------------------------------- Part B
def gen_b(case, rep_i):
    """rows for one replicate; returns (rows, meta, n_nominal)."""
    n = 1000
    ps, pb, ts, tb, draws_s, draws_b = 0.8, 0.8, 300, 1000, 1, 1
    seed = int(hashlib.sha256(f"ODD|{case}|{rep_i}".encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    heavy = const = trunc = groups = partial = nocost = noin = zero = False
    if case == "B02_all_correct": ps = pb = 1.0
    if case == "B03_all_wrong": ps = pb = 0.0
    if case == "B04_small_always_wrong": ps, pb = 0.0, 1.0
    if case == "B05_same_cost_no_saving": ts = tb
    if case == "B06_small_costs_zero": zero = True
    clip = case == "B07b_heavy_tail_within_caps"
    if case in ("B07_heavy_tail_cost", "B07b_heavy_tail_within_caps"): heavy = True
    if case == "B08_constant_cost": const = True
    if case == "B09_big_worse_than_small": ps, pb = 0.9, 0.7
    if case == "B10_clearly_infeasible_gap": ps, pb = 0.5, 0.9
    if case == "B11_n_30": n = 30
    if case == "B12_n_100": n = 100
    if case == "B13_unequal_draws": draws_s, draws_b = 16, 1
    if case == "B14_all_truncated": trunc = True
    if case == "B15_one_group_per_question": groups = True
    if case == "B16_partial_overlap_70pct": partial = True
    if case == "B17_missing_cost_usd": nocost = True
    if case == "B18_missing_in_tokens": noin = True
    rows = []
    for i in range(n):
        u = rng.random()
        for m, p, base_t, nd in ((SMALL, ps, ts, draws_s), (BIG, pb, tb, draws_b)):
            if partial and m == BIG and rng.random() > 0.7:
                continue
            for d in range(nd):
                ok = (u < p) if d == 0 else (rng.random() < p)
                if const:
                    ot = base_t
                elif heavy:
                    ot = max(1, int(base_t * math.exp(rng.gauss(0, 2.5) - 2.5 ** 2 / 2)))
                    if clip:
                        ot = min(ot, 8192 if m == SMALL else 32768)
                else:
                    ot = base_t + rng.randint(-40, 40)
                it = 0 if (noin or (zero and m == SMALL)) else 100
                if zero and m == SMALL:
                    ot = 0
                cu = 1e-7 if m == SMALL else 5e-6
                cost = None if (nocost and rng.random() < 0.1) else (ot + it) * cu
                rows.append(Row(qid=f"q{i}", model=m, draw=d, correct=bool(ok), out_tokens=ot, in_tokens=it,
                                finish="length" if trunc else "stop", cost_usd=cost,
                                group=f"g{i}" if groups else None))
    return rows, to_meta(meta_dict({SMALL: 8192, BIG: 32768}))


def run_b(args):
    case, rep_i = args
    try:
        rows, meta = gen_b(case, rep_i)
        res = audit_pool("lrb_odd", rows, meta)
        return {"case": case, "rep": rep_i, "res": res}
    except Exception as e:                                           # noqa: BLE001
        return {"case": case, "rep": rep_i, "exception": f"{type(e).__name__}: {e}", "tb": traceback.format_exc()[-600:]}


def judge_b(results):
    out = {}
    for case, (kind, val) in EXPECT_B.items():
        rs = [r for r in results if r["case"] == case]
        exc = [r for r in rs if "exception" in r]
        measures = {}
        not_audited = 0
        for r in rs:
            if "exception" in r:
                continue
            if "_not_audited" in r["res"]:
                not_audited += 1
                continue
            for m, b in r["res"].items():
                d = measures.setdefault(m, {"GO": 0, "NO-GO": 0, "INCONCLUSIVE": 0, "NOT RUN": 0})
                d[b["verdict"]] = d.get(b["verdict"], 0) + 1
        o = {"kind": kind, "threshold": val, "reps": len(rs), "exceptions": len(exc), "not_audited": not_audited,
             "verdict_counts_by_measure": measures}
        if exc:
            o["first_exception"] = exc[0]["exception"]
        if kind == "no_exception":
            o["pass"] = len(exc) == 0
        elif kind == "never_go":
            go = {m: d.get("GO", 0) / max(1, sum(d.values())) for m, d in measures.items()}
            o["go_rate_by_measure"] = go
            o["pass"] = len(exc) == 0 and all(g <= val for g in go.values())
        elif kind == "go_rate_min":
            go = {m: d.get("GO", 0) / max(1, sum(d.values())) for m, d in measures.items()}
            o["go_rate_by_measure"] = go
            o["pass"] = len(exc) == 0 and any(g >= val for g in go.values())
        out[case] = o
    return out


# --------------------------------------------------------------------------- Part C
_REAL = {}


def real_pool(name):
    if name not in _REAL:
        _REAL.clear()
        rows, rerr, meta, merr = load_pool_v1(Path(REAL) / name)
        _REAL[name] = (rows, meta)
    return _REAL[name]


def real_cfg(x, rows, meta):
    pair = {"small": x["small"], "big": x["big"]}
    q = common_questions(rows, pair["small"], pair["big"])
    sub = [r for r in rows if r.model in (pair["small"], pair["big"]) and r.qid in q]
    grid = policy_grid(sub, meta, pair, L)
    ms = [m for m in measures_for(x["pool"], sub, meta, pair, L) if m["name"] == x["measure"]][0]
    a = L["audit"]
    cfg = config_from_dict({"small": pair["small"], "big": pair["big"], "alpha": a["alpha"], "delta": a["delta"], "s": a["s"],
                            "salt": a["salt"], "cost_test": a["cost_test"], "cost": ms["cost"], "policies": grid,
                            "design": a["design"], "claim": "relative", "eps": a["eps"]})
    return sub, cfg


def brief(rep):
    v = rep["R1_verdict"]; a = v.get("action") or {}; cs = v.get("certified_saving") or {}
    return {"verdict": v["verdict"], "chosen": v.get("chosen"), "Q": a.get("questions_needed"), "type": a.get("type"),
            "S_star": cs.get("value")}


def run_c(x):
    rows, meta = real_pool(x["pool"])
    sub, cfg = real_cfg(x, rows, meta)
    info = {"pool": x["pool"], "lock": lock_hash(LOCK), "lock_status": L["status"]}
    base = make_report(sub, meta, cfg, input_info=info)
    out = {"config": f"{x['pool']}|{x['small']}|{x['big']}|{x['measure']}", "n": len({r.qid for r in sub}),
           "base": brief(base), "base_sha16": sha16(base), "C0_matches_map": sha16(base) == x["report_sha16"]}
    seed = int(hashlib.sha256(("ODD|C|" + out["config"]).encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)

    def go(rows2, cfg2=cfg, meta2=meta):
        try:
            rep = make_report(rows2, meta2, cfg2, input_info=info)
            return brief(rep), sha16(rep)
        except Exception as e:                                       # noqa: BLE001
            return {"exception": f"{type(e).__name__}: {e}"}, None
    sh = sub[:]; rng.shuffle(sh)
    b, h = go(sh); out["C1_shuffle_rows"] = {"brief": b, "same_hash": h == out["base_sha16"], "same_brief": b == out["base"]}
    ren = [dataclasses.replace(r, qid="Q" + hashlib.sha256(("r|" + r.qid).encode()).hexdigest()[:12]) for r in sub]
    b, h = go(ren); out["C2_rename_qids"] = {"brief": b, "same_hash": h == out["base_sha16"], "same_brief": b == out["base"]}
    if x["measure"] == "usd":
        cfg3 = copy.deepcopy(cfg)
        cost3 = dict(cfg.cost) if isinstance(cfg.cost, dict) else None
        sc = [dataclasses.replace(r, cost_usd=None if r.cost_usd is None else r.cost_usd * 1000.0) for r in sub]
        a = L["audit"]
        pair = {"small": x["small"], "big": x["big"]}
        ms = [m for m in measures_for(x["pool"], sc, meta, pair, L) if m["name"] == "usd"][0]
        cfg3 = config_from_dict({"small": pair["small"], "big": pair["big"], "alpha": a["alpha"], "delta": a["delta"], "s": a["s"],
                                 "salt": a["salt"], "cost_test": a["cost_test"], "cost": ms["cost"], "policies": policy_grid(sc, meta, pair, L),
                                 "design": a["design"], "claim": "relative", "eps": a["eps"]})
        b, h = go(sc, cfg3); out["C3_cost_x1000"] = {"brief": b, "same_brief": b == out["base"]}
    else:
        out["C3_cost_x1000"] = {"skipped": "token measure has no money unit"}
    extra = [r for r in rows if r.model not in (x["small"], x["big"])][:2000]
    noise = [dataclasses.replace(r, model="ZZ-extra-model") for r in extra]
    allr = sub + noise
    qc = common_questions(allr, x["small"], x["big"])
    b, h = go([r for r in allr if r.model in (x["small"], x["big"]) and r.qid in qc]); out["C4_extra_model"] = {"brief": b, "same_brief": b == out["base"]}
    dup = sub + [dataclasses.replace(r, qid=r.qid + "#dup") for r in sub]
    b, h = go(dup); out["C5_duplicate_questions"] = {"brief": b, "same_verdict": b.get("verdict") == out["base"]["verdict"],
                                                      "S_star_base": out["base"]["S_star"], "S_star_dup": b.get("S_star")}
    return out


def init_c():
    pass


# --------------------------------------------------------------------------- main
if __name__ == "__main__":
    out = Path(OUT); out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    tmp = tempfile.mkdtemp(prefix="odd_")
    ra, eq = part_a(tmp)
    A = judge_a(ra)
    json.dump({"cases": A, "equalities": eq}, open(out / "odd_A.json", "w"), indent=1, sort_keys=True)
    print(f"A done: {sum(v['pass'] for v in A.values())}/{len(A)} as declared, {time.time() - t0:.0f}s", flush=True)
    jobs = [(c, i) for c in EXPECT_B for i in range(R_REPS)]
    with Pool(WORKERS) as P:
        res_b = []
        for k, r in enumerate(P.imap_unordered(run_b, jobs, chunksize=4), 1):
            res_b.append(r)
            if k % 200 == 0:
                print(f"B {k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    res_b.sort(key=lambda r: (r["case"], r["rep"]))
    B = judge_b(res_b)
    json.dump({"cases": B}, open(out / "odd_B.json", "w"), indent=1, sort_keys=True)
    with open(out / "odd_B_raw.jsonl", "w") as f:
        for r in res_b:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    print(f"B done: {sum(v['pass'] for v in B.values())}/{len(B)} as declared, {time.time() - t0:.0f}s", flush=True)
    sys.path.insert(0, f"{ROOT}/protocols/v3_decision/m4")
    import m4_run as M
    allx = [x for x in M.select(MAP) if x["tier"] in ("primary", "secondary")]
    allx.sort(key=lambda x: hashlib.sha256(("odd|" + M.config_id(x)).encode()).hexdigest())
    chosen = sorted(allx[:24], key=lambda x: (x["pool"], x["small"], x["big"], x["measure"]))
    with Pool(WORKERS) as P:
        res_c = P.map(run_c, chosen, chunksize=1)
    json.dump({"configs": res_c}, open(out / "odd_C.json", "w"), indent=1, sort_keys=True)
    C = {}
    for t in ("C1_shuffle_rows", "C2_rename_qids", "C3_cost_x1000", "C4_extra_model", "C5_duplicate_questions"):
        rs = [r[t] for r in res_c if "skipped" not in r[t]]
        C[t] = {"expected": EXPECT_C[t], "n": len(rs)}
        if t == "C1_shuffle_rows":
            C[t]["pass"] = all(r["same_hash"] for r in rs)
        elif t in ("C2_rename_qids", "C3_cost_x1000", "C4_extra_model"):
            C[t]["same_brief"] = sum(r["same_brief"] for r in rs)
            C[t]["pass"] = all(r["same_brief"] for r in rs)
        else:
            C[t]["same_verdict"] = sum(r["same_verdict"] for r in rs)
            C[t]["pass"] = None
    C["C0_base_matches_map"] = sum(r["C0_matches_map"] for r in res_c)
    json.dump(C, open(out / "odd_C_summary.json", "w"), indent=1, sort_keys=True)
    print("C:", json.dumps(C, sort_keys=True), f"{time.time() - t0:.0f}s")
    shutil.rmtree(tmp, ignore_errors=True)
