"""Study B, Deviation B-4: grade ARC-Challenge completions by the preregistered rule "exact option letter".

CPU only. Reads a pool (<pool>.jsonl.gz) and its text sidecar (<pool>.text.jsonl.gz) and the item file written by
caac.data.benchmarks.load_arc_challenge (id, question with the labelled choices, answer key). Writes a NEW pool
(<out>/<pool name>) and leaves the input untouched. Only these fields of a completion change:
    answer      = the chosen option label, lower case ("c", "3"), or None
    answer_raw  = the chosen option label as written in the item ("C", "3"), or None
    correct     = answer == gold label (case-insensitive)
Everything else (correct_legacy, tokens, finish_reason, seed, confidences, the pool header) is copied as is.
The record gets meta["arc_regrade"] = {"rule": RULE_ID, "extracted_from": "text sidecar"}.

Rule (fixed before any Study B audit; the file's sha256 is recorded in HASHES.txt):
 E1  Take the content of the LAST \\boxed{...} in the generated text (balanced braces). None if there is no \\boxed.
 E2  Clean it: drop $, unwrap \\text/\\textbf/\\textit/\\mathrm/\\mathbf/\\mbox{...}, collapse white space.
 E3  Label form. With L the item's labels (A-D/E or 1-4): the cleaned string is  L,  (L)  or  L followed by . ) : or -  and then
     the option text (white space around L allowed). Letters are matched case-insensitively, digits exactly.
     A bare article such as "A butterfly ..." is NOT a label (a label must be followed by . ) : - or the end).
 E3b A label followed by white space and then exactly the text of that same option ("C the soil" when option C is "the soil") is a label.
 E4  Otherwise, if the cleaned string equals the text of exactly one option, that option's label. "Equals" is tested first with a fine key
     (LaTeX command names dropped, lower case, white space and brackets dropped, . + - / % kept, so "+1" and "-1" stay apart) and,
     only if that finds no option, with a coarse key (letters and digits only). Anything else: None (graded incorrect).
 Precedence: when a label and an option text are both present and point to different options, the LABEL wins (the preregistered
     answer is the option letter); such cases are counted and reported.
 Truncation: no special case. A completion that reached the token cap is graded like any other (correct only if its last
     \\boxed{} already held the right label); the pool's vote code already leaves cut samples out of votes.
"""
from __future__ import annotations
import argparse, gzip, hashlib, json, re, sys
from collections import Counter
from pathlib import Path

RULE_ID = "arc-exact-letter-v1"
WRAP = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|mbox)\s*\{")


def boxed_all(t: str) -> list[str]:
    out = []
    for m in re.finditer(r"\\boxed\{", t):
        d, i = 1, m.end()
        while i < len(t) and d > 0:
            d += (t[i] == "{") - (t[i] == "}")
            i += 1
        if d == 0:
            out.append(t[m.end():i - 1])
    return out


def unwrap(s: str) -> str:
    s = s.replace("$", "")
    s = re.sub(r"\\[,;:! ]", " ", s)          # \, \; \: \! and "\ " are spacing only
    while True:                      # remove \text{ ... } wrappers, keep the content
        m = WRAP.search(s)
        if not m:
            break
        d, i = 1, m.end()
        while i < len(s) and d > 0:
            d += (s[i] == "{") - (s[i] == "}")
            i += 1
        inner = s[m.end():i - 1] if d == 0 else s[m.end():]
        s = s[:m.start()] + inner + (s[i:] if d == 0 else "")
    return re.sub(r"\s+", " ", s).strip()


def norm_text(s: str) -> str:
    """Coarse key: LaTeX command names removed, lower case, letters and digits only."""
    s = re.sub(r"\\[A-Za-z]+", "", s)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def norm_fine(s: str) -> str:
    """Fine key: like norm_text but keeps . + - / % so that "+1" and "-1", or "1.5" and "15", stay apart."""
    s = re.sub(r"\\[A-Za-z]+", "", s).lower()
    s = re.sub(r"[^a-z0-9.+\-/%]", "", s)
    return s.rstrip(".")


def same_text(a: str, b: str) -> bool:
    return norm_fine(a) == norm_fine(b) or (norm_text(a) == norm_text(b) and
                                            norm_fine(a).replace(".", "") == norm_fine(b).replace(".", ""))


def option_hits(s: str, labels, texts) -> list[str]:
    """Options whose text equals s: the fine key first, the coarse key only if the fine one finds none."""
    hits = [l for l in labels if norm_fine(texts[l]) == norm_fine(s)]
    if not hits:
        hits = [l for l in labels if norm_text(texts[l]) == norm_text(s)]
    return hits


def parse_item(question: str) -> tuple[list[str], dict[str, str]]:
    lines = question.split("\n")[1:] if "\n" in question else []
    labels, texts = [], {}
    for ln in lines:
        m = re.match(r"^([A-Za-z0-9]+)\. (.*)$", ln)
        if m:
            labels.append(m.group(1)); texts[m.group(1)] = m.group(2)
    return labels, texts


def extract(text: str | None, labels: list[str], texts: dict[str, str]):
    """Return (label or None, branch, text_label): text_label is the option the TEXT points to when it disagrees with the label, else None."""
    if not text:
        return None, "no_boxed", None
    b = boxed_all(text)
    if not b:
        return None, "no_boxed", None
    s = unwrap(b[-1])
    lab_by_key = {l.lower() if l.isalpha() else l: l for l in labels}
    alt = "|".join(re.escape(k) for k in sorted(lab_by_key, key=len, reverse=True))
    # (a) bare label, optionally in parentheses
    m = re.fullmatch(rf"\(?\s*({alt})\s*\)?\s*\.?", s, flags=re.I)
    if m:
        return lab_by_key[m.group(1).lower() if m.group(1).isalpha() else m.group(1)], "bare", None
    # (b) label followed by . ) : - and then the option text
    m = re.match(rf"^\(?\s*({alt})\s*[\.\):\-]\s*(.*)$", s, flags=re.I | re.S)
    if m:
        key = m.group(1).lower() if m.group(1).isalpha() else m.group(1)
        lab = lab_by_key[key]
        rest = norm_text(m.group(2))
        other = None
        if rest:
            same = option_hits(m.group(2), labels, texts)
            if len(same) == 1 and same[0] != lab:
                other = same[0]
        return lab, "label+text", other
    # (c) option text only
    if norm_text(s):
        hits = option_hits(s, labels, texts)
        if len(hits) == 1:
            return hits[0], "text_only", None
    # (d) label, white space, then exactly the text of THAT label ("C \\text{ the soil}" written without a delimiter)
    m = re.match(rf"^\(?\s*({alt})\s+(.+)$", s, flags=re.I | re.S)
    if m:
        key = m.group(1).lower() if m.group(1).isalpha() else m.group(1)
        lab = lab_by_key[key]
        if lab in option_hits(m.group(2), labels, texts):
            return lab, "label+text", None
    return None, "unmatched", None


def open_gz(p, mode="rt"):
    return gzip.open(p, mode, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pool"); ap.add_argument("items"); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--show", type=int, default=0)
    a = ap.parse_args()
    pool = Path(a.pool); out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    side = pool.with_name(pool.name.replace(".jsonl.gz", ".text.jsonl.gz"))
    items = {x["id"]: x for x in json.load(open(a.items, encoding="utf-8"))}
    texts = {}
    for ln in open_gz(side):
        d = json.loads(ln); texts[d["query_id"]] = d
    st = Counter(); out_rows = []
    old_ok_new_bad = 0; gains = 0; conflicts = []
    for ln in open_gz(pool):
        r = json.loads(ln); qid = r["query_id"]
        it = items[qid]; labels, opts = parse_item(it["question"])
        assert r["gold"] == it["answer"], (qid, r["gold"], it["answer"])
        t = texts[qid]
        comps = [r["greedy"]] + r["samples"]
        txs = [t["greedy_text"]] + t["sample_texts"]
        assert len(comps) == len(txs)
        for c, tx in zip(comps, txs):
            lab, branch, other = extract(tx, labels, opts)
            st[branch] += 1
            if other is not None:
                st["conflict"] += 1
                st["conflict_ok_by_label"] += lab.lower() == r["gold"].lower()
                st["conflict_ok_by_text"] += other.lower() == r["gold"].lower()
                conflicts.append((qid, r["gold"], lab, other, unwrap(boxed_all(tx)[-1])[:70]))
            new_ok = lab is not None and lab.lower() == r["gold"].lower()
            if c["correct"] and not new_ok: old_ok_new_bad += 1
            if new_ok and not c["correct"]: gains += 1
            c["answer"] = lab.lower() if lab is not None else None
            c["answer_raw"] = lab
            c["correct"] = bool(new_ok)
            st["n"] += 1; st["correct"] += new_ok
            if branch == "unmatched":                       # sensitivity only (not used for grading)
                bx = boxed_all(tx); u = unwrap(bx[-1]) if bx else ""
                mm = re.match(rf"^\(?({'|'.join(re.escape(l) for l in labels)})\b", u, flags=re.I)
                st["unmatched_label_first"] += mm is not None
                st["lenient_extra_ok"] += bool(mm) and mm.group(1).lower() == r["gold"].lower() and not new_ok
            if c["finish_reason"] == "length": st["cut"] += 1; st["cut_correct"] += new_ok
        r.setdefault("meta", {})
        r["meta"]["arc_regrade"] = {"rule": RULE_ID, "extracted_from": "text sidecar"}
        out_rows.append(r)
    outp = out_dir / pool.name
    with open_gz(outp, "wt") as f:
        for r in out_rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
    G = [r["greedy"]["correct"] for r in out_rows]
    S = [c["correct"] for r in out_rows for c in r["samples"]]
    n = st["n"]
    rep = {"pool": pool.name, "questions": len(out_rows), "completions": n,
           "branches": {k: st[k] for k in ("bare", "label+text", "text_only", "unmatched", "no_boxed")},
           "conflicts_letter_vs_text": st["conflict"],
           "conflicts_correct_if_label_wins": st["conflict_ok_by_label"],
           "conflicts_correct_if_text_wins": st["conflict_ok_by_text"],
           "greedy_acc": round(sum(G) / len(G), 4), "sample_acc": round(sum(S) / len(S), 4),
           "unmatched_that_start_with_a_label": st["unmatched_label_first"],
           "sensitivity_extra_correct_if_those_read_as_that_label": st["lenient_extra_ok"],
           "old_correct_now_incorrect": old_ok_new_bad, "newly_correct": gains,
           "cut_completions": st["cut"], "cut_correct": st["cut_correct"]}
    print(json.dumps(rep, indent=1))
    if a.show:
        print("conflicts (qid, gold, label, option the text points to, boxed text):")
        for c in conflicts[:a.show]: print("  ", c)
    (out_dir / (pool.name + ".regrade_report.json")).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
