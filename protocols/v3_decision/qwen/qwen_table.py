"""Writes tables/tab_qwen.tex and tables/tab_qwen_x4.tex from the audit outputs. Usage: python3 qwen_table.py QWEN_DIR TABLE_DIR"""
import json, sys, glob, os
Q, T = sys.argv[1], sys.argv[2]
ab = {"INCONCLUSIVE": "INC.", "NO-GO": "NO-GO", "GO": "GO"}
def verdict(d, pool, meas):
    return ab[json.load(open(f"{Q}/{d}/reports/{pool}__Qwen3.5-2B__Qwen3.5-9B__{meas}.json"))["R1_verdict"]["verdict"]]
fr = json.load(open(f"{Q}/frontier_rel.json"))
pct = lambda x: f"{100*x:.1f}".replace("-", "$-$")
pct0 = lambda x: f"{100*x:.0f}".replace("-", "$-$")
rows = []
for pool, name in (("qwen_math500", "MATH-500"), ("qwen_gsm8k", "GSM8K")):
    for meas, lab in (("tokens_params", "$\\lambda=4.5$"), ("tokens_lambda1", "$\\lambda=1$")):
        f = fr[f"{pool}__{meas}"]; s = f["small_only"]
        rows.append(" & ".join([f"{name}, {lab}", pct(f["big_only_error"]), pct(s["risk"]), pct0(s["saving"]), pct0(f["best_saving_among_within_eps"]),
            verdict("out_rel", pool, meas), verdict("out_abs", pool, meas), verdict("out_legacy_rel", pool, meas), verdict("out_legacy_abs", pool, meas)]) + " \\\\")
tab = r"""\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{2.2pt}
\resizebox{\columnwidth}{!}{\begin{tabular}{@{}lrrrrcccc@{}}
\toprule
& \multicolumn{4}{c}{Observed on the 4 \& 8 questions' replay, \%} & \multicolumn{2}{c}{Verdict, main grade} & \multicolumn{2}{c}{Legacy grade}\\
\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}
Pool, cost & 9B err. & 2B err. & 2B saving & best saving & Rel. & Abs. & Rel. & Abs.\\ \midrule
""".replace("4 \\& 8 questions' replay", "candidate grid") + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\caption{Our Qwen3.5-2B$\to$9B pair under the draft lock (hash \texttt{57cb9bb5\dots}), test split opened once. \emph{9B err.}: error of the large model alone. \emph{2B err., 2B saving}: the small model alone (one greedy answer, escalation when it has no answer). \emph{Best saving}: the largest observed saving among candidates whose observed excess error over the 9B is at most $\varepsilon=0.02$; negative means a cost increase. Verdicts at $\delta=0.10$, $s=0.20$, $\varepsilon=0.02$ (relative) and $\alpha=0.10$ (absolute), 50 candidates on GSM8K and 90 on MATH-500; ``Legacy grade'' re-audits the same generations with the earlier rule-based grader. Source: \texttt{results/qwen}.}
\label{tab:qwen}
\end{table}
"""
open(f"{T}/tab_qwen.tex", "w").write(tab)
x = json.load(open(f"{Q}/x4_summary.json")); r2 = []
for pool, name in (("qwen_math500", "MATH-500"), ("qwen_gsm8k", "GSM8K")):
    for m in ("Qwen3.5-2B", "Qwen3.5-9B"):
        v = x[f"{pool}|{m}"]
        r2.append(f"{name} & {m} & {v['greedy_median']:,.0f} & {v['greedy_mean']:,.0f} & {v['greedy_p99_over_median']:.1f} & {v['all_p99_over_median']:.1f} & {100*v['share_generations_truncated']:.1f} & {100*v['share_tokens_in_truncated']:.1f} \\\\".replace(",", "{,}"))
tab2 = r"""\begin{table}[t]\centering\scriptsize\setlength{\tabcolsep}{2.2pt}
\resizebox{\columnwidth}{!}{\begin{tabular}{@{}llrrrrrr@{}}
\toprule
Pool & Model & Median & Mean & p99/med. & p99/med. & Cut, \% & Tokens in cut, \%\\
& & \multicolumn{2}{c}{greedy answer} & greedy & all draws & \multicolumn{2}{c}{all draws}\\ \midrule
""" + "\n".join(r2) + r"""
\bottomrule
\end{tabular}}
\caption{Generated tokens per question of the Qwen pools (descriptive). \emph{Cut}: share of generations that hit the cap (8{,}192 tokens on GSM8K, 24{,}576 on MATH-500); \emph{Tokens in cut}: share of all generated tokens that sit in them. Source: \texttt{results/qwen/x4\_summary.json}.}
\label{tab:qwen_x4}
\end{table}
"""
open(f"{T}/tab_qwen_x4.tex", "w").write(tab2)
