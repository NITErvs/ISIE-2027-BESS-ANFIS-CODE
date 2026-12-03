"""LaTeX tables of the R2 paper from results/summary_r2.json and results/summary_r2b.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.environ.get("PAPER_DIR", os.path.join(HERE, "paper_tables"))
os.makedirs(PAPER, exist_ok=True)
S = json.load(open(os.path.join(HERE, "results", "summary_r2.json")))
B = json.load(open(os.path.join(HERE, "results", "summary_r2b.json"))) if os.path.exists(
    os.path.join(HERE, "results", "summary_r2b.json")) else {}


def f(v, d=1):
    return f"{v:.{d}f}"


# ---------------- Table III: comparison
rows = []
bl = S["baselines"]; fr = S["oracle_fraction"]
order = [("No BESS", "No BESS"), ("Droop (standard)", "Droop, standard"), ("Droop (tuned, median)", "Droop, tuned"),
         ("MPC receding", "MPC, receding"), ("MPC oracle", "MPC, oracle")]
for k, lab in order:
    v = bl[k]
    dmg = "--" if v["damage_per_day"] == 0 else f(v["damage_per_day"] * 1e4, 2)
    rows.append(f"{lab} & {f(v['J'])} & {f(100 * fr[k], 1)} & {f(v['pcc_below_hot'], 0)} & {f(v['lw_below_hot'], 0)} & {dmg} & ${f(v['loss_cost'], 1)}$ \\\\")
rows.append(r"\midrule")
for k, lab in (("MPA", "ANFIS, MPA"), ("PSO", "ANFIS, PSO"), ("PSO-warm", "ANFIS, LSE + PSO")):
    v = S["main"][k]; md = v["median"]
    rows.append(f"{lab} & {f(md['J'])} & {f(100 * fr['ANFIS-' + k + ' (median)'], 1)} & "
                f"{f(md['pcc_below_hot'], 0)} & {f(md['lw_below_hot'], 0)} & {f(md['damage_per_day'] * 1e4, 2)} & ${f(md['loss_cost'], 1)}$ \\\\")
tab = r"""\begin{table}[!t]
\centering
\caption{Test results on 48 unseen scenarios (tuned droop and ANFIS: column-wise medians of five and ten seeds); minutes per hot day below 0.95~pu at bus~18 and load-weighted over the feeder}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l r r r r r r@{}}
\toprule
 & & Oracle & \multicolumn{2}{c}{Min/hot day} & $\Delta x$ & Loss \\
\cmidrule(lr){4-5}
Controller & $J$ & share, \% & bus 18 & feeder & ($10^{-4}$/d) & (USD/d) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(PAPER, "tab_main.tex"), "w").write(tab)

# ---------------- Table IV: ablations (TLW and linear: 10 seeds; input ablations: 5 seeds)
if B.get("abl"):
    rows = []
    for lab in ("TLW (proposed)", "Linear cost", "No SOH input", "No f input"):
        if lab not in B["abl"]:
            continue
        name = {"TLW (proposed)": "TLW cost (proposed)", "No f input": "No frequency input"}.get(lab, lab)
        md = B["abl"][lab]["median"]
        per = B["abl"][lab]["per_seed"]
        import numpy as np
        lv = [float(np.median([p["damage_by_soh"][i] for p in per])) * 1e4 for i in range(3)]
        rows.append(f"{name} & {f(md['pcc_below_hot'], 1)} & {f(lv[0], 2)} & {f(lv[1], 2)} & {f(lv[2], 2)} & {f(md['J'])} \\\\")
    tab = r"""\begin{table}[!t]
\centering
\caption{Ablations of the LSE-started ANFIS-PSO (test medians of ten seeds; five without an input)}
\label{tab:abl}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{@{}l r r r r r@{}}
\toprule
 & Min/hot day & \multicolumn{3}{c}{$\Delta x$ ($10^{-4}$/day) at SOH} & $J$ \\
Variant & at bus 18 & 1.00 & 0.92 & 0.84 & test \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(PAPER, "tab_abl.tex"), "w").write(tab)

# ---------------- Table V: faults
if B.get("faults"):
    rows = []
    for name in ("stuck output", "erratic output", "NaN output", "sign inversion", "V-sensor stuck at 1.08 pu"):
        d = B["faults"][name]
        a, fo, fe = d["no safety layer"], d["filter only"], d["filter + escalation"]
        act = []
        if fe["t_fallback"] is not None:
            act.append(f"fb {fe['t_fallback']:.0f}")
        if fe["t_trip"] is not None:
            act.append(f"trip {fe['t_trip']:.0f}")
        rows.append(f"{name.replace('NaN', 'non-finite')} & {f(a['vmin_window'], 3)} & {f(a['soc_out_min'], 0)} & {f(a['ramp_viol'], 0)} & "
                    f"{f(fo['vmin_window'], 3)} & {f(fe['vmin_window'], 3)} & {', '.join(act) or '--'} \\\\")
    tab = r"""\begin{table}[!t]
\centering
\caption{Faults injected 12:00--12:30 on the day of Fig.~\ref{fig:day}: minimum $V_{18}$ in 12:00--13:00 (pu), minutes outside the SOC window and with ramp violations, and escalation time (min; fb: fallback)}
\label{tab:fault}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}l r r r r r l@{}}
\toprule
 & \multicolumn{3}{c}{No safety layer} & Filter & \multicolumn{2}{c}{Filter + escalation} \\
Fault & $V_{\min}$ & SOC & ramp & $V_{\min}$ & $V_{\min}$ & action \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(PAPER, "tab_fault.tex"), "w").write(tab)
print("tables written")
