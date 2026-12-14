"""LaTeX tables of the R3 paper from results/summary_r3.json and results/summary_r3b.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.environ.get("PAPER_DIR", os.path.join(HERE, "paper_tables"))
os.makedirs(PAPER, exist_ok=True)
S = json.load(open(os.path.join(HERE, "results", "summary_r3.json")))
B = json.load(open(os.path.join(HERE, "results", "summary_r3b.json"))) if os.path.exists(
    os.path.join(HERE, "results", "summary_r3b.json")) else {}


def f(v, d=1):
    return f"{v:.{d}f}"


# ---------------- Table III: comparison
rows = []
bl = S["baselines"]; fr = S["oracle_fraction"]
order = [("No BESS", "No BESS"), ("Droop (standard)", "Droop, standard"), ("Droop (tuned, median)", "Droop, tuned"),
         ("Droop (SOC-restoring, median)", "Droop, SOC-restoring"),
         ("MPC receding", "MPC, receding"), ("MPC oracle", "MPC, oracle")]
for k, lab in order:
    if k not in bl:
        continue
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
\caption{Test results on 48 unseen scenarios (droops and ANFIS: column-wise medians of five and ten seeds; oracle share: fraction of the oracle's cost reduction; minutes per hot day below 0.95~pu at bus~18 and load-weighted over the feeder)}
\label{tab:main}
\footnotesize
\setlength{\tabcolsep}{2.7pt}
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

# ---------------- Table IV: faults (one window, three layers) and the extended grid (full chain)
if B.get("faults"):
    rows = []
    G = B.get("fault_grid", {}).get("faults", {})
    for name in ("stuck output", "erratic output", "NaN output", "sign inversion", "V-sensor stuck at 1.08 pu"):
        d = B["faults"][name]
        a, fo, fe = d["no safety layer"], d["filter only"], d["filter + escalation"]
        act = []
        if fe["t_fallback"] is not None:
            act.append(f"fb {fe['t_fallback']:.0f}")
        if fe["t_trip"] is not None:
            act.append(f"trip {fe['t_trip']:.0f}")
        g = G.get(name)
        if g:
            gd = f"{100 * g['rate']:.1f}" if g["rate"] < 0.9995 else "100"
            dl = (f"{g['delay_min']:.0f}--{g['delay_max']:.0f}" if g["delay_min"] != g["delay_max"] else f"{g['delay_min']:.0f}") if g["delay_min"] is not None else "--"
        else:
            gd, dl = "--", "--"
        rows.append(f"{name.replace('NaN', 'non-finite').replace(' at 1.08 pu', '')} & {f(a['vmin_window'], 3)} & {f(fo['vmin_window'], 3)} & "
                    f"{f(fe['vmin_window'], 3)} & {', '.join(act) or '--'} & {gd} & {dl} \\\\")
    tab = r"""\begin{table}[!t]
\centering
\caption{30-min faults: at noon of the day of Fig.~\ref{fig:day}, minimum $V_{18}$ by layer (pu) and escalation time (min; fb: fallback); over 10 policies, 48 scenarios and six onsets, share detected and delay}
\label{tab:fault}
\footnotesize
\setlength{\tabcolsep}{2.2pt}
\begin{tabular}{@{}l r r r l r r@{}}
\toprule
 & \multicolumn{4}{c}{One window} & \multicolumn{2}{c}{Grid} \\
\cmidrule(lr){2-5}\cmidrule(l){6-7}
Fault & none & filter & + esc. & action & \% & min \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    open(os.path.join(PAPER, "tab_fault.tex"), "w").write(tab)
print("tables written")
