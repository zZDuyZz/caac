"""G2-G5 (design: DECISION_g2345_before_run.md + ADDENDUM). Usage: python g2345.py REPO_ROOT PART OUT.json [WORKERS]
PART in g3 g4 g2 g5"""
import hashlib, json, math, sys, time
from multiprocessing import Pool
import numpy as np

ROOT, PART, OUT = sys.argv[1:4]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
for p in ("src", "protocols/v3_decision/baselines", "protocols/v3_decision/relative",
          "protocols/v3_decision/relative_rounds/v311"):
    sys.path.insert(0, f"{ROOT}/{p}")
import bl_w1 as W                                    # noqa: E402,F401
from bl_methods import R                             # noqa: E402
import bl_methods as BM                              # noqa: E402
import v311_methods as C                             # noqa: E402
from caac.pool_v1.audit import _order, DEFAULT_SALT  # noqa: E402

EPS, S, DELTA, MODES, BATCH = 0.02, 0.20, 0.10, ("F2", "H1"), 50


def seed(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()[:15], 16)


def truth_ok(pol, kind):
    Ea, Eb = R.ea_eb(kind)
    c, q, a, b = pol
    return q * (b - a) <= EPS + 1e-12 and q - c * Ea / Eb >= S - 1e-12


def draw(pols, kind, n, rng, repeat=False):
    """W1 arithmetic (bl_w1.draw). repeat=True: every policy uses the first policy's routing and error draws."""
    P = len(pols)
    A = R.draw_cost(rng, kind, R.MEAN_A, n); B = R.draw_cost(rng, kind, R.MEAN_B, n)
    big_err = rng.random(n) < R.R_B
    D = np.zeros((P, n)); Cc = np.zeros((P, n))
    for k, (c, q, a, b) in enumerate(pols):
        if not repeat or k == 0:
            small = rng.random(n) < q
            u = rng.random(n)
        dk = np.where(big_err, np.where(u < a / R.R_B, -1.0, 0.0), np.where(u < b / (1 - R.R_B), 1.0, 0.0))
        D[k] = np.where(small, dk, 0.0)
        Cc[k] = c * A + np.where(small, 0.0, B)
    order = np.array(_order([f"q{i}" for i in range(n)], DEFAULT_SALT))
    D = D[:, order]; Cc = Cc[:, order]; Bo = B[order]
    a_max = max(max(c for c, *_ in pols), 1e-9) * R.cap(kind, R.MEAN_A); b_max = R.cap(kind, R.MEAN_B)
    lo, hi = -(a_max + S * b_max), (1 - S) * b_max
    lo_pol = np.array([-(c * R.cap(kind, R.MEAN_A) + S * b_max) for c, *_ in pols])
    return D, (1 - S) * Bo[None, :] - Cc, Cc.mean(axis=1), lo, hi, lo_pol


def run(D, d, mc, lo_pol, lo, hi):
    o = C.run_cands(D, d, mc, lo_pol, lo, hi, names=MODES)
    return {v: np.asarray(o[v][1]) for v in MODES}


def cell(args):
    world, pols, kind, n, r0, r1, tag, repeat, extra = args
    ok = np.array([truth_ok(p, kind) for p in pols])
    res = {v: [0, 0, 0] for v in MODES}           # go, wrong, correct
    ctrl = {k: [0, 0] for k in ("a_F2", "b_mode", "c_select", "d_peek")}
    for rep in range(r0, r1):
        rng = np.random.default_rng(seed(tag, world, n, rep))
        D, d, mc, lo, hi, lo_pol = draw(pols, kind, n, rng, repeat)
        ch = run(D[None], d[None], mc[None], lo_pol, lo, hi)
        for v in MODES:
            c = int(ch[v][0])
            if c >= 0:
                res[v][0] += 1; res[v][1] += int(not ok[c]); res[v][2] += int(ok[c])
        if extra == "g5":
            cF, cH = int(ch["F2"][0]), int(ch["H1"][0])
            for key, c in (("a_F2", cF), ("b_mode", cF if cF >= 0 else cH)):
                if c >= 0:
                    ctrl[key][0] += 1; ctrl[key][1] += int(not ok[c])
            sd = lambda X: X.std(axis=1)  # noqa: E731
            zq = np.where(sd(D) > 0, (EPS - D.mean(1)) / np.maximum(sd(D), 1e-300) * math.sqrt(n), np.where(D.mean(1) < EPS, np.inf, -np.inf))
            zs = np.where(sd(d) > 0, d.mean(1) / np.maximum(sd(d), 1e-300) * math.sqrt(n), np.where(d.mean(1) > 0, np.inf, -np.inf))
            k = int(np.argmax(np.minimum(zq, zs)))
            cs = run(D[None, [k]], d[None, [k]], mc[None, [k]], lo_pol[[k]], lo, hi)["F2"][0]
            if cs >= 0:
                ctrl["c_select"][0] += 1; ctrl["c_select"][1] += int(not ok[k])
            h = n // 2
            got = -1
            for sl in (slice(0, h), slice(h, n), slice(0, n)):
                c = int(run(D[None, :, sl], d[None, :, sl], mc[None], lo_pol, lo, hi)["F2"][0])
                if c >= 0:
                    got = c; break
            if got >= 0:
                ctrl["d_peek"][0] += 1; ctrl["d_peek"][1] += int(not ok[got])
    return world, n, r0, res, ctrl


def worlds(part):
    U = "uniform"
    Ea, Eb = R.ea_eb(U)
    qb = (1, 0.7, 0.03, 0.03 + EPS * (1 + 1e-6) / 0.7)             # quality boundary, claim false by a hair
    sb = (1, S - 1e-6 + Ea / Eb, 0.03, 0.03)                       # saving boundary
    feas = (1, 0.7, 0.03, 0.03 + 0.01 / 0.7)
    W_ = []
    if part == "g3":
        for nm, p in (("quality_boundary", qb), ("saving_boundary", sb)):
            W_ += [(nm, [p], U, n, "g3", False, 20000) for n in (150, 300, 600, 1200, 2400)]
    elif part == "g4":
        for P in (1, 5, 10, 30, 100):
            for n in (300, 1200):
                W_.append((f"indep_P{P}", [qb] * P, U, n, "g4", False, 5000))
                W_.append((f"repeat_P{P}", [qb] * P, U, n, "g4", True, 5000))
                W_.append((f"power_P{P}", [feas] + [qb] * (P - 1), U, n, "g4", False, 5000))
    elif part in ("g2a", "g2b"):
        skipped = 0
        for kind in ("uniform", "lognorm"):
            ea, eb = R.ea_eb(kind)
            base = []
            for q in (0.3, 0.5, 0.7, 0.9):
                for a in (0.0, 0.015, 0.03):
                    for f in (1.01, 1.1, 1.25):
                        c = round((q - S - 0.1) * eb / ea, 12); b = a + EPS * f / q
                        if c < 0 or b > 0.97:
                            skipped += 1; continue
                        base.append((f"q{q}_a{a}_f{f}_{kind}", (c, q, a, b)))
            for g in (0.01, 0.05):
                base.append((f"sav_g{g}_{kind}", (1, S * (1 - g) + ea / eb, 0.03, 0.03)))
            for nm, p in base:
                for two in (False, True):
                    pols = [p, (1, 0.40, 0.03, 0.035)] if two else [p]
                    W_ += [(nm + ("_two" if two else "_one"), pols, kind, n, part, False, 2000) for n in (150, 600, 2400)]
        print("skipped cells", skipped, flush=True)
    elif part == "g5":
        for nm, (pols, kind, _) in R.SCEN.items():
            W_ += [(nm, pols, kind, n, "g5", False, 1000) for n in R.NS]
    return W_


def main():
    part = PART
    ws = worlds("g2a" if part == "g2a" else part)
    if part == "g2b":                                  # stage 2: top 5 of stage 1, fresh seeds, R = 20,000
        st1 = json.load(open(sys.argv[5]))["cells"]
        top = sorted(st1, key=lambda c: -max(c[v]["wrong"] for v in MODES) / c["reps"])[:5]
        keep = {(c["world"], c["n"]) for c in top}
        ws = [(w, p, k, n, "g2b", rp, 20000) for (w, p, k, n, _, rp, _) in worlds("g2a") if (w, n) in keep]
    jobs = [(w, p, k, n, r0, min(R_, r0 + BATCH), tag, rp, part) for (w, p, k, n, tag, rp, R_) in ws
            for r0 in range(0, R_, BATCH)]
    t0 = time.time(); acc = {}
    with Pool(WORKERS) as P:
        for i, (w, n, r0, res, ctrl) in enumerate(P.imap_unordered(cell, jobs, chunksize=1)):
            acc[(w, n, r0)] = (res, ctrl)
            if i % 500 == 0:
                print(f"{i}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    cells = []
    for (w, p, k, n, tag, rp, R_) in ws:
        parts = [acc[key] for key in acc if key[:2] == (w, n)]
        row = {"world": w, "n": n, "reps": R_, "kind": k, "policies": p, "repeat": rp,
               "claim_true": bool(any(truth_ok(x, k) for x in p))}
        for v in MODES:
            row[v] = dict(zip(("go", "wrong", "correct"), [sum(r[0][v][j] for r in parts) for j in range(3)]))
        if part == "g5":
            for key in ("a_F2", "b_mode", "c_select", "d_peek"):
                row[key] = dict(zip(("go", "wrong"), [sum(r[1][key][j] for r in parts) for j in range(2)]))
        cells.append(row)
    json.dump({"part": part, "cells": cells, "seconds": round(time.time() - t0)}, open(OUT, "w"), indent=1)
    print("seconds", round(time.time() - t0))


if __name__ == "__main__":
    main()
