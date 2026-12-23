"""Check 3: MMLU part of RouterBench on the questions of MMLU-Redux, with three sets of labels.
Usage: PYTHONPATH=src python build_redux.py ROUTERBENCH_0SHOT.pkl MMLU_REDUX_DIR OUT_DIR
Costs are stored in units of 1e-8 USD, as in the earlier RouterBench run (rb/encode_cost.py)."""
import collections, glob, json, re, sys
from pathlib import Path
import pandas as pd, pyarrow as pa
src, red, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
L = []
for f in glob.glob(f"{red}/*/*.arrow"):
    with pa.memory_map(f) as s: L.append(pa.ipc.open_stream(s).read_all().to_pandas().assign(subject=f.split("/")[-2]))
X = pd.concat(L, ignore_index=True)
nz = lambda s: re.sub(r"\W+", "", str(s)).lower()
key = lambda q, o: nz(q) + "|" + "|".join(sorted(nz(z) for z in o))        # RouterBench shuffles the options, so letters are mapped by option text
def letter1(v):                                              # one corrected letter, or None
    v = str(v).strip()
    if re.fullmatch(r"[A-D]", v): return v
    return "ABCD"[int(float(v))] if re.fullmatch(r"[0-3](\.0)?", v) else None
K = collections.defaultdict(list)
for r in X.to_dict("records"): K[key(r["question"], r["choices"])].append(r)
d = pd.read_pickle(src); d = d[d.eval_name.str.startswith("mmlu-")]
mods = [c for c in d.columns if "|" not in c and c not in ("sample_id", "prompt", "eval_name", "oracle_model_to_route_to")]
def split(p):
    p = p if isinstance(p, str) else p
    p = eval(p)[0] if isinstance(p, str) and p.startswith("[") else (p[0] if isinstance(p, (list, tuple)) else p)
    b = p.split("correct answer.\n\n", 1)[1].rsplit("\nPrint only", 1)[0]
    m = re.match(r"(.*?)\nA\) (.*?)\nB\) (.*?)\nC\) (.*?)\nD\) (.*)$", b, re.S)
    return m.group(1), m.groups()[1:]
def letter(t):
    t = t if isinstance(t, str) else str(t); t = eval(t)[0] if t.startswith("[") else t
    m = re.search(r"\b([A-D])\b", re.sub(r"(?i)answer\s*:?", " ", t)); return m.group(1) if m else None
rows, st, agree, tot, amb = [], collections.Counter(), collections.Counter(), collections.Counter(), 0
for r in d.to_dict("records"):
    q, o = split(r["prompt"]); h = K.get(key(q, o))
    if not h: continue
    if len({(z["error_type"], str(z["answer"])) for z in h}) > 1: amb += 1; continue
    z = h[0]; e = z["error_type"]; pos = [nz(v) for v in o]
    if len(set(pos)) < 4: amb += 1; continue
    at = lambda k: "ABCD"[pos.index(nz(z["choices"][k]))]; gold = at(int(z["answer"])); w = letter1(z["correct_answer"]) if e == "wrong_groundtruth" else None
    new = at("ABCD".index(w)) if w else None
    st[e] += 1; rec = dict(qid=r["sample_id"], subject=z["subject"], type=e, gold=gold, new=new, m={})
    for m in mods:
        a = letter(r[m + "|model_response"]); c = float(r[m]); tot[m] += 1; agree[m] += (a == gold) == (c == 1.0)
        rec["m"][m.split("/")[-1]] = (c == 1.0, a, float(r[m + "|total_cost"]))
    rows.append(rec)
S = dict(matched=len(rows), ambiguous=amb, types=dict(st), relabelled=sum(x["new"] is not None for x in rows), parser_agreement={m.split("/")[-1]: agree[m] / tot[m] for m in mods})
print(json.dumps(S, indent=1)); out.mkdir(parents=True, exist_ok=True); (out / "build.json").write_text(json.dumps(S, indent=1)); 
json.dump(rows, open(out / "rows_all.json", "w"))
from caac.pool_v1.io import write_rows
from caac.pool_v1.schema import FORMAT, VERSION, Row
flag = lambda x: x["type"] not in ("ok", "expert")
runs = {"original": rows, "dropped": [x for x in rows if not flag(x)], "regraded": [x for x in rows if not flag(x) or x["new"]]}
for name, R in runs.items():
    A, caps = [], {}
    for x in R:
        for m, (ok, a, usd) in x["m"].items():
            c = int(round(usd * 1e8)); caps[m] = max(caps.get(m, 0), c)
            A.append(Row(qid=x["qid"], model=m, draw=0, correct=(a == x["new"]) if name == "regraded" and x["new"] else ok, cost_usd=usd, out_tokens=c, in_tokens=0, group=x["subject"], finish=None))
    A.sort(key=lambda r: (r.model, r.qid, r.draw)); p = out / name / "rb_mmlu"; p.mkdir(parents=True, exist_ok=True); write_rows(A, p / "rows.jsonl.gz")
    meta = {"format": FORMAT, "version": VERSION, "source": {"name": "RouterBench 0-shot (withmartian/routerbench), MMLU questions in MMLU-Redux 2.0", "url": "https://huggingface.co/datasets/withmartian/routerbench", "version_or_sha": name},
            "grader": {"kind": "other", "name": "RouterBench performance" + (", regraded by MMLU-Redux where one letter is corrected" if name == "regraded" else "")}, "answer_equivalence": "none", "answer_keys": False, "caps": caps,
            "notes": "k=1; out_tokens = round(cost_usd*1e8)", "adapter": {"name": "label_checks.build_redux", "draw0": "the single generation"}}
    (p / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n"); print(name, len(R))
