"""Label-correction sensitivity (7 Dec 2026): apply the hand-read corrections of GRADER_AUDIT_*.md to raw pool files.

  python label_corrections.py IN_DIR OUT_DIR           # strict + lenient corrections, every raw {gsm8k,math500}_{qs,qb}.jsonl.gz
  python label_corrections.py IN_DIR OUT_DIR --arc-bound   # ARC only: extreme bound, every completion without a letter counts as correct

IN_DIR files are never changed; OUT_DIR gets rewritten copies and corrections.json (every flipped completion counted by rule).
Rules are exact string matches on (gold, extracted answer) or the regular expressions below; they are the pairs the author read and judged
(grader too strict -> correct; grader too lenient -> wrong). Nothing here is used for a verdict of the paper: it is a sensitivity check.
"""
import gzip, json, re, sys, os, collections
from pathlib import Path

STRICT_EXACT = {
    ("(0,9) \\cup (9,36)", "0 < x < 9 \\text{ or } 9 < x < 36"),
    ("(0,9) \\cup (9,36)", "(0 < x < 9) \\cup (9 < x < 36)"),
    ("(-\\infty, 2) \\cup (3, \\infty)", "\\{x \\mid x < 2 \\text{ or } x > 3\\}"),
    ("(3,4]", "3 < \\lambda \\le 4"),
    ("4210_{5}", "(4210)_5"), ("4343_6", "(4343)_6"),
    ("\\text{(B)}", "textbf{(B)}"),
    ("\\begin{pmatrix} -18 \\\\ -49 \\\\ 96 \\end{pmatrix}", "(-18,\\ -49,\\ 96)"),
    ("\\begin{pmatrix} -7 \\\\ 16 \\\\ 5 \\end{pmatrix}", "(-7, 16, 5)"),
    ("-\\sqrt{3}", "-1.732"), ("6", "6."), ("12\\pi", "37.70"),
    ("8", "8\\"), ("20", "20\\%\\) of her total work time editing the song."),
    ("50", "30 \\text{ minutes} + 20 \\text{ minutes} = 50 \\text{ minutes}"),
    ("6", "6th place"),
}
LENIENT_EXACT = {(".0000672", "0.0000668"), ("1", "1, 1"), ("4", "4 \\text{ minutes and } 18 \\text{ seconds}")}
ID2 = "\\begin{pmatrix} -1 & 0 \\\\ 0 & -1 \\end{pmatrix}"
TIME = re.compile(r"^2:00\s*(\\,)?\s*(\\text\{\s*)?pm\}?$", re.I)
UNIT = re.compile(r"^(\d+)(\.00)?\s+(dollars|roses)(\s+per week)?$")


def ordinal12(a):
    s = a.replace(" ", "").replace("\\)", "")
    return re.fullmatch(r"12(\^\{\\(text|mathrm)\{th\}\}|\^\\mathrm\{th\}|\^\{th\}|th)(\\text\{grade\}|grade)?", s) is not None


def rule(gold, ans):
    """-> ('strict', name) | ('lenient', name) | None"""
    if (gold, ans) in STRICT_EXACT: return "strict", "exact-pair"
    if (gold, ans) in LENIENT_EXACT: return "lenient", "exact-pair"
    if gold == "12" and ordinal12(ans): return "strict", "ordinal-12"
    if gold == "2" and TIME.match(ans): return "strict", "time-2pm"
    m = UNIT.match(ans)
    if m and re.sub(r"\D", "", m.group(1)) == gold: return "strict", "unit-word"
    if gold == "\\begin{pmatrix} -1 & 0 \\\\ 0 & -1 \\end{pmatrix}" and (ans in ("-I", "-\\mathbf{I}") or (ans.startswith(ID2) and ans.endswith("**"))): return "strict", "identity-matrix"
    if gold == "\\begin{pmatrix} 16/49 \\\\ 48/49 \\\\ 24/49 \\end{pmatrix}" and ans.replace(" ", "") == "\\frac{1}{49}\\begin{pmatrix}16\\\\48\\\\24\\end{pmatrix}": return "strict", "scalar-matrix"
    if gold == "180^\\circ" and ans.startswith("180^\\circ ") and len(ans) > 12: return "strict", "answer-then-prose"
    if gold == "3 \\pm 2 \\sqrt{2}" and ans.startswith("\\tan\\left(\\frac{1}{2}\\arcsin"): return "strict", "tan-cot-form"
    if gold == "333" and "997^{-1} = 333" in ans: return "lenient", "prose-contains-value"
    return None


def main():
    IN, OUT = Path(sys.argv[1]), Path(sys.argv[2]); arc = "--arc-bound" in sys.argv
    OUT.mkdir(parents=True, exist_ok=True)
    counts = collections.defaultdict(lambda: collections.Counter())
    for f in sorted(IN.glob("*.jsonl.gz")):
        if ".text." in f.name or ".tok." in f.name: continue
        bench = f.name.split("_")[0]
        if arc != (bench == "arc"): continue
        out = []
        for line in gzip.open(f, "rt", encoding="utf-8"):
            r = json.loads(line)
            for c in [r["greedy"]] + list(r["samples"]):
                a = c.get("answer_raw") or c.get("answer")
                if arc:
                    if c.get("answer") in (None, "") and c.get("finish_reason") != "length" and not c.get("correct"):
                        c["correct"] = True; counts[f.name]["unmatched->correct"] += 1
                    continue
                if a is None or c.get("finish_reason") == "length": continue
                k = rule(r["gold"], a)
                if k is None: continue
                kind, name = k
                if kind == "strict" and not c["correct"]:
                    c["correct"] = True; counts[f.name][f"strict:{name}"] += 1
                elif kind == "lenient" and c["correct"]:
                    c["correct"] = False; counts[f.name][f"lenient:{name}"] += 1
            out.append(r)
        with gzip.open(OUT / f.name, "wt", encoding="utf-8", newline="\n") as g:
            for r in out: g.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    json.dump({k: dict(v) for k, v in counts.items()}, open(OUT / "corrections.json", "w"), indent=1, sort_keys=True)
    for k, v in counts.items(): print(k, sum(v.values()), dict(v))


main()
