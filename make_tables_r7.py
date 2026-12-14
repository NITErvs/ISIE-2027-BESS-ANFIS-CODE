"""R7: as make_tables_r6.py with the search-budget study (summary_r7_budget.json, stability_r7.json) and a Table II row
for the ANFIS searched with 40 000 evaluations; the row of the ANFIS trained without the filter is dropped. R6: as make_tables_r5.py with ten seeds of each droop, robustness_r6.json and the TLW-shape sensitivity. R5 (6-page version): Table II without the MPA and cold-start PSO rows; otherwise as R4.
R4: every number of the paper from the result files, and the three result tables as LaTeX.
Inputs: summary_r3.json, summary_r3b.json (baselines, R3 policies, droop lives), summary_r4.json (R4 families: test metrics
and service life), summary_r4b.json (safety layer and visited-state gain), stability_onset.json, mpc_oracle.npz.
Statistical plan as in R3: paired Wilcoxon over the shared seeds for TLW vs linear costs, Holm over the four planned
comparisons (damage, damage ratio, hot-day minutes below 0.95 pu at bus 18, J); service life tested separately; input
ablations by exact Mann-Whitney with Holm over (J, damage, ratio, life); ANFIS vs droop seeds by exact Mann-Whitney and a
Welch TOST with the pre-specified margin of 1 % of the droop's median J.
Writes results/paper_numbers_r7.json and, with --tex DIR, tab_main.tex (Table II of the R5 paper) and, for reference,
the ablation and fault tables of R4 (tab_abl.tex, tab_fault.tex; their numbers are quoted in the R5 text) in DIR."""
import json, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
L = lambda f: json.load(open(os.path.join(OUT, f)))
S3, S3b, S4, S4b, ON = L("summary_r3.json"), L("summary_r3b.json"), L("summary_r4.json"), L("summary_r4b.json"), L("stability_onset.json")
A = 0.05
med = lambda v: float(np.median(v))


def fam(lab, k):
    return np.array([p[k] for p in sorted(S4[lab]["per_seed"], key=lambda p: p["seed"])])


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    return adj.tolist()


def hl(d):
    d = np.asarray(d, float); w = (d[:, None] + d[None, :]) / 2.0
    return float(np.median(w[np.triu_indices(len(d))]))


def welch_ci(x, y, conf=0.90):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = x.mean() - y.mean(); vx = x.var(ddof=1) / len(x); vy = y.var(ddof=1) / len(y); se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    tc = stats.t.ppf(1 - (1 - conf) / 2, df)
    return float(m), float(m - tc * se), float(m + tc * se), float(se), float(df)


def tost_welch(x, y, delta):
    m, lo, hi, se, df = welch_ci(x, y)
    pl = 1 - stats.t.cdf((m + delta) / se, df); pu = stats.t.cdf((m - delta) / se, df)
    return dict(mean_diff=m, ci90=[lo, hi], delta=delta, p=float(max(pl, pu)), equivalent=bool(max(pl, pu) < A))


N = {}
B = S3["baselines"]
J0, Jo = B["No BESS"]["J"], B["MPC oracle"]["J"]
share = lambda J: 100 * (J0 - J) / (J0 - Jo)
dt = S3["droop_tuned_seeds"]; ds = S3["droop_soc_seeds"]
anf = "R4 TLW"
JA = fam(anf, "J")

# ---------------- main comparison (R4 policy, filter in the loop)
N["anfis_J"] = med(JA); N["anfis_share"] = share(med(JA))
N["anfis_J_iqr"] = [float(np.percentile(JA, 25)), float(np.percentile(JA, 75))]
jd = np.array([q["J"] for q in dt]); jsoc = np.array([q["J"] for q in ds])
N["vs_tuned"] = dict(median_droop=med(jd), range_droop=[float(jd.min()), float(jd.max())], n_below_all=int((JA < jd.min()).sum()),
                     p=float(stats.mannwhitneyu(JA, jd, method="exact").pvalue))
cd = B["Droop (tuned, median)"]
comp = lambda m: dict(V=20 * m["JV"], d=m["Jd"], f=m["Jf"], E=100 * m["JE"], J=m["J"])
ca = [comp(p) for p in S4[anf]["per_seed"]]; cdd = comp(cd)
N["advantage_vs_tuned_median"] = {k: med([cdd[k] - c[k] for c in ca]) for k in cdd}
jn = fam(anf, "J_noE"); jdn = np.array([q["J_noE"] for q in dt]); jsn = np.array([q["J_noE"] for q in ds])
N["noE_vs_tuned"] = dict(anfis=med(jn), droop=med(jdn), n_below_all=int((jn < jdn.min()).sum()),
                         p=float(stats.mannwhitneyu(jn, jdn, method="exact").pvalue))
dA = fam(anf, "damage_per_day")
N["vs_soc"] = dict(median_droop=med(jsoc), p=float(stats.mannwhitneyu(JA, jsoc, method="exact").pvalue),
                   noE=dict(anfis=med(jn), droop=med(jsn), p=float(stats.mannwhitneyu(jn, jsn, method="exact").pvalue)),
                   damage=dict(anfis=med(dA), droop=med([q["damage_per_day"] for q in ds]),
                               p=float(stats.mannwhitneyu(dA, [q["damage_per_day"] for q in ds], method="exact").pvalue)),
                   tost=tost_welch(JA, jsoc, 0.01 * med(jsoc)))
JC = fam("R4 Linear x1.84", "J")
N["linc_vs_soc"] = dict(median=med(JC), p=float(stats.mannwhitneyu(JC, jsoc, method="exact").pvalue), tost=tost_welch(JC, jsoc, 0.01 * med(jsoc)))
N["damage_vs_tuned"] = dict(anfis=med(dA), droop=med([q["damage_per_day"] for q in dt]),
                            p=float(stats.mannwhitneyu(dA, [q["damage_per_day"] for q in dt], method="exact").pvalue))
N["damage_vs_mpc"] = dict(max_seed=float(dA.max()), oracle=B["MPC oracle"]["damage_per_day"], receding=B["MPC receding"]["damage_per_day"])
# R3 -> R4 (same warm start and seed, other fitness)
J3 = np.array([p["J"] for p in sorted(S4["R3 TLW"]["per_seed"], key=lambda p: p["seed"])])
N["r3_to_r4"] = dict(J_r3=med(J3), J_r4=med(JA), hl=hl(JA - J3), n_r4_higher=int((JA > J3).sum()),
                     p=float(stats.wilcoxon(JA, J3).pvalue),
                     p_damage=float(stats.wilcoxon(dA, fam("R3 TLW", "damage_per_day")).pvalue),
                     p_life=float(stats.wilcoxon(fam(anf, "life_years"), fam("R3 TLW", "life_years")).pvalue))
N["chatter"] = dict(r4_unfiltered=med(fam(anf, "chatter_unfiltered")), r4_filtered=med(fam(anf, "chatter_filtered")),
                    r3_unfiltered=S3["chatter"]["ANFIS, LSE + PSO (unfiltered)"]["median"],
                    r3_filtered=S3["chatter"]["ANFIS, LSE + PSO (filtered)"]["median"], droop=S3["chatter"]["Droop (tuned)"]["median"])

# ---------------- degradation cost: paired over the ten shared seeds (R3 plan)
PLAN = ["damage_per_day", "ratio_084_100", "pcc_below_hot", "J"]
N["paired"] = {}
for a, b in (("R4 TLW", "R4 Linear"), ("R4 TLW", "R4 Linear x1.84"), ("R4 Linear x1.84", "R4 Linear")):
    T = {}
    for k in PLAN + ["life_years", "life_viol_h_per_year", "efc_per_day"]:
        x, y = fam(a, k), fam(b, k)
        T[k] = dict(a=med(x), b=med(y), n_a_lower=int((x < y).sum()), n_a_higher=int((x > y).sum()),
                    p=float(stats.wilcoxon(x, y).pvalue), hl=hl(x - y))
    for k, ph in zip(PLAN, holm([T[k]["p"] for k in PLAN])):
        T[k]["p_holm"] = ph
    N["paired"][f"{a} | {b}"] = T
N["damage_reduction_vs_linear_pct"] = 100 * (1 - med(fam("R4 TLW", "damage_per_day")) / med(fam("R4 Linear", "damage_per_day")))
# input ablations (exact Mann-Whitney, Holm over J, damage, ratio, life)
N["abl"] = {}
for lab, f in (("No SOH", "R4 No SOH"), ("No f", "R4 No f")):
    ks = ["J", "damage_per_day", "ratio_084_100", "life_years"]
    T = {k: dict(with_=med(fam(anf, k)), without=med(fam(f, k)), p=float(stats.mannwhitneyu(fam(anf, k), fam(f, k), method="exact").pvalue)) for k in ks}
    for k, ph in zip(ks, holm([T[k]["p"] for k in ks])):
        T[k]["p_holm"] = ph
    N["abl"][lab] = T
# service life
lt = S3b["life"]
N["life"] = {lab: med(fam(lab, "life_years")) for lab in S4}
N["life_viol"] = {lab: med(fam(lab, "life_viol_h_per_year")) for lab in S4}
N["life_droops"] = dict(tuned=lt["Droop (tuned, median)"]["years"],
                        tuned_range=[min(d["years"] for d in S3b["life_droop_seeds"]), max(d["years"] for d in S3b["life_droop_seeds"])],
                        soc=lt["Droop (SOC-restoring, median)"]["years"], standard=lt["Droop (standard)"]["years"],
                        standard_viol=lt["Droop (standard)"]["viol_h_per_year"])
N["w_sens"] = S3b["w_sensitivity"]

# ---------------- safety layer and stability
fg = S4b["fault_grid"]
N["safety"] = dict(eps=S4b["escalation"]["eps"], max_excess=S4b["escalation"]["max_training_excess"], vdir=S4b["directional"]["vdir"],
                   false_alarm=S4b["false_alarm"], rep_seed=S4b["representative"]["seed"])
N["grid"] = {k: {f: dict(rate=100 * v["rate"], delay=[v["delay_min"], v["delay_max"]], undetected=v["undetected"],
                         harmful=v["undetected_harmful"], extra_max=v["undetected_extra_min_max"], trips=v["trips"],
                         by_onset={p["onset_h"]: 100 * p["detected"] / p["n"] for p in v["by_onset"]})
                 for f, v in g["faults"].items()} for k, g in fg.items()}
st = S4b["stability"]
G4 = st["per_family"]["warmf"]
N["stability"] = dict(Sp=st["Sp"], Sq=st["Sq"], onset={a: v["measured"] for a, v in ON["rows"][2]["onset"].items()},
                      onset_all=[{a: v["measured"] for a, v in r["onset"].items()} for r in ON["rows"]],
                      max_range=[min(q["max"] for q in G4), max(q["max"] for q in G4)],
                      p99_range=[min(q["p99"] for q in G4), max(q["p99"] for q in G4)],
                      median_range=[min(q["median"] for q in G4), max(q["median"] for q in G4)],
                      frac_gt1_range=[100 * min(q["frac_gt1"] for q in G4), 100 * max(q["frac_gt1"] for q in G4)],
                      n_over_limit=int(sum(q["frac_gt_lim"] > 0 for q in G4)),
                      over_limit=[dict(seed=q["seed"], pct=100 * q["frac_gt_lim"], max=q["max"]) for q in G4 if q["frac_gt_lim"] > 0])
for o in N["stability"]["over_limit"]:
    o["chatter_filtered"] = [p["chatter_filtered"] for p in S4[anf]["per_seed"] if p["seed"] == o["seed"]][0]
mo = np.load(os.path.join(OUT, "mpc_oracle.npz"), allow_pickle=True)
N["mpc"] = dict(n_solves_max=int(mo["n_solves"].max()), n_solves_median=float(np.median(mo["n_solves"])), verr_max=float(np.nanmax(mo["verr_max"])))
RB = json.load(open(os.path.join(OUT, "robustness_r6.json")))
N["robustness"] = RB["stats"]
N["robustness_safety"] = {lev: dict(flags=RB["results"][lev]["false_alarm"]["flags"], fallbacks=RB["results"][lev]["false_alarm"]["fallbacks"], sign_rate=100 * RB["results"][lev]["sign_inversion"]["rate"], harmful=RB["results"][lev]["sign_inversion"]["harmful_misses"]) for lev in ("moderate", "strong")}
N["life_nof"] = float(np.median(fam("R4 No f", "life_years")))
# R6: SOC-restoring droop against the tuned droop (ten seeds each), and the TLW-shape sensitivity
N["soc_vs_tuned"] = dict(n_soc=int(jsoc.size), n_tuned=int(jd.size), n_below_all=int((jsoc < jd.min()).sum()),
                         p=float(stats.mannwhitneyu(jsoc, jd, method="exact").pvalue))
N["n_seeds"] = dict(anfis=int(JA.size), tuned=int(jd.size), soc=int(jsoc.size))
N["tlw_sens"] = json.load(open(os.path.join(OUT, "summary_r6_tlw.json")))
# R7: search budget
BU = json.load(open(os.path.join(OUT, "summary_r7_budget.json")))
ST7 = json.load(open(os.path.join(OUT, "stability_r7.json")))
N["budget"] = dict(families={k: dict(n=v["n"], median=v["median"]) for k, v in BU["families"].items()}, comparisons=BU["comparisons"],
                   heterogeneous={k: {q: v[q] for q in v if q != "per_seed"} for k, v in BU["heterogeneous"].items()},
                   n_val_best_at_end_6k=int(sum(p["sel_eval"] >= 5700 for p in BU["families"]["ANFIS 6k"]["per_seed"])),
                   stability={t: dict(n_over_lim=int(sum(q["frac_gt_lim"] > 0 for q in v)), max_frac_over_lim=float(max(q["frac_gt_lim"] for q in v)),
                                      chatter_median=float(np.median([q["chatter_filtered"] for q in v])),
                                      chatter_max=float(max(q["chatter_filtered"] for q in v))) for t, v in ST7.items()})
N["budget"]["share_40k"] = 100 * (B["No BESS"]["J"] - BU["families"]["ANFIS 40k"]["median"]["J"]) / (B["No BESS"]["J"] - B["MPC oracle"]["J"])
json.dump(N, open(os.path.join(OUT, "paper_numbers_r7.json"), "w"), indent=1, default=float)

# ---------------- LaTeX tables
if "--tex" in sys.argv:
    D = sys.argv[sys.argv.index("--tex") + 1]
    os.makedirs(D, exist_ok=True)
    f1 = lambda x: f"{x:.1f}"
    rows = []
    for nm, lab in (("No BESS", "No BESS"), ("Droop (standard)", "Droop, standard"), ("Droop (tuned, median)", "Droop, tuned"),
                    ("Droop (SOC-restoring, median)", "Droop, SOC-restoring"), ("MPC receding", "MPC, receding"), ("MPC oracle", "MPC, oracle")):
        m = B[nm]
        rows.append(f"{lab} & {f1(m['J'])} & {f1(share(m['J']))} & {m['pcc_below_hot']:.0f} & {m['lw_below_hot']:.0f} & "
                    + ("--" if nm == "No BESS" else f"{m['damage_per_day']*1e4:.2f}") + f" & ${m['loss_cost']:.1f}$ \\\\")
    rows.append("\\midrule")
    mm = {k: med(fam(anf, k)) for k in ("J", "pcc_below_hot", "lw_below_hot", "damage_per_day", "loss_cost")}
    rows.append(f"ANFIS, LSE + PSO & {f1(mm['J'])} & {f1(share(mm['J']))} & {mm['pcc_below_hot']:.0f} & {mm['lw_below_hot']:.0f} & {mm['damage_per_day']*1e4:.2f} & ${mm['loss_cost']:.1f}$ \\\\")
    from evaluate_r3 import load_runs as _lr, metrics as _mt, eval_anfis as _ea
    ms = [_mt(_ea(r["sel"], r["mask"])) for r in _lr("warmf40k", "PSO")]
    m4 = {k: float(np.median([q[k] for q in ms])) for k in ("J", "pcc_below_hot", "lw_below_hot", "damage_per_day", "loss_cost")}
    N["budget"]["table_row_40k"] = m4
    cmp_ = lambda q: dict(V=20 * q["JV"], d=q["Jd"], f=q["Jf"], E=100 * q["JE"], J=q["J"])
    ca = [cmp_(q) for q in ms]; cs = [cmp_(q) for q in S3["droop_soc_seeds"]]
    N["budget"]["components"] = {"ANFIS 40k": {k: float(np.median([q[k] for q in ca])) for k in ca[0]},
                                 "SOC droop": {k: float(np.median([q[k] for q in cs])) for k in cs[0]}}
    # R8: the same budget with a training penalty on visited loop gains above 4 (summary_r8.json from evaluate_r8.py)
    mg = None
    if os.path.exists(os.path.join(OUT, "summary_r8.json")):
        S8 = json.load(open(os.path.join(OUT, "summary_r8.json")))
        mgs = [_mt(_ea(r["sel"], r["mask"])) for r in _lr("warmf40kg", "PSO")]
        mg = {k: float(np.median([q[k] for q in mgs])) for k in ("J", "pcc_below_hot", "lw_below_hot", "damage_per_day", "loss_cost")}
        N["gain"] = dict(table_row=mg, share=share(mg["J"]), n=S8["n"], median=S8["median"], comparisons=S8["comparisons"],
                         heterogeneous={k: {kk: vv for kk, vv in v.items() if kk != "per_seed"} for k, v in S8["heterogeneous"].items()},
                         gain_max_range=[min(q["gain_max"] for q in S8["per_seed"]), max(q["gain_max"] for q in S8["per_seed"])],
                         n_seeds_over_limit=int(sum(q["frac_gt_lim"] > 0 for q in S8["per_seed"])))
    json.dump(N, open(os.path.join(OUT, "paper_numbers_r7.json"), "w"), indent=1)
    rows.append(f"ANFIS, scaled budget & {f1(m4['J'])} & {f1(share(m4['J']))} & {m4['pcc_below_hot']:.0f} & {m4['lw_below_hot']:.0f} & {m4['damage_per_day']*1e4:.2f} & ${m4['loss_cost']:.1f}$ \\\\")
    if mg is not None:
        rows.append(f"\\quad with gain penalty & {f1(mg['J'])} & {f1(share(mg['J']))} & {mg['pcc_below_hot']:.0f} & {mg['lw_below_hot']:.0f} & {mg['damage_per_day']*1e4:.2f} & ${mg['loss_cost']:.1f}$ \\\\")
    open(os.path.join(D, "tab_main.tex"), "w").write(r"""\begin{table}[!t]
\centering
\caption{Test results on 48 unseen scenarios (seed medians; oracle share: fraction of the oracle's cost reduction; minutes per hot day below 0.95~pu, at bus~18 and load-weighted)}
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
""")
    rows = []
    for lab, nm in (("R4 TLW", "TLW cost (proposed)"), ("R4 Linear", "Linear cost, $w=1$"), ("R4 Linear x1.84", "Linear cost, $w=1.84$"),
                    ("R4 No SOH", "No SOH input$^{\\ast}$"), ("R4 No f", "No frequency input$^{\\ast}$")):
        dm = np.median(np.array([p["damage_by_soh"] for p in S4[lab]["per_seed"]]), 0) * 1e4
        rows.append(f"{nm} & {med(fam(lab, 'pcc_below_hot')):.1f} & {dm[0]:.2f} & {dm[1]:.2f} & {dm[2]:.2f} & {med(fam(lab, 'J')):.2f} & {med(fam(lab, 'life_years')):.1f} \\\\")
    open(os.path.join(D, "tab_abl.tex"), "w").write(r"""\begin{table}[!t]
\centering
\caption{Ablations of the LSE-started ANFIS-PSO trained with the output filter (test medians of ten seeds; $^{\ast}$five seeds) and median service life}
\label{tab:abl}
\footnotesize
\setlength{\tabcolsep}{2.4pt}
\begin{tabular}{@{}l r r r r r r@{}}
\toprule
 & Min/hot & \multicolumn{3}{c}{$\Delta x$ ($10^{-4}$/d) at SOH} & & Life \\
\cmidrule(lr){3-5}
Variant & day, bus 18 & 1.00 & 0.92 & 0.84 & $J$ & (years) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    names = [("stuck output", "stuck output"), ("erratic output", "erratic output"), ("NaN output", "non-finite output"),
             ("sign inversion", "sign inversion"), ("V-sensor stuck at 1.08 pu", "V-sensor stuck")]
    rows = []
    for k, lab in names:
        w = S4b["faults"][k]
        a = w["filter + escalation"]
        act = ("fb %.0f" % a["t_fallback"]) if a["t_fallback"] is not None else "--"
        if a["t_trip"] is not None:
            act += ", trip %.0f" % a["t_trip"]
        g0, g1 = N["grid"]["without directional check"][k], N["grid"]["with directional check"][k]
        dl = g1["delay"]
        rows.append(f"{lab} & {w['no safety layer']['vmin_window']:.3f} & {w['filter only']['vmin_window']:.3f} & {a['vmin_window']:.3f} & {act} & "
                    f"{g0['rate']:.1f} & {g1['rate']:.1f} & " + (f"{dl[0]:.0f}" if dl[0] == dl[1] else f"{dl[0]:.0f}--{dl[1]:.0f}") + " \\\\")
    open(os.path.join(D, "tab_fault.tex"), "w").write(r"""\begin{table}[!t]
\centering
\caption{30-min faults: at noon of the day of Fig.~\ref{fig:day}, minimum $V_{18}$ by layer (pu) and escalation time (min; fb: fallback); over 10 policies, 48 scenarios and six onsets, share detected without and with the directional check and delay (min)}
\label{tab:fault}
\footnotesize
\setlength{\tabcolsep}{1.9pt}
\begin{tabular}{@{}l r r r l r r r@{}}
\toprule
 & \multicolumn{4}{c}{One window} & \multicolumn{3}{c}{Grid} \\
\cmidrule(lr){2-5}\cmidrule(l){6-8}
Fault & none & filter & + esc. & action & \% & + dir. & min \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
print(json.dumps({k: N[k] for k in ("anfis_J", "anfis_share", "vs_tuned", "advantage_vs_tuned_median", "noE_vs_tuned", "vs_soc", "linc_vs_soc",
                                     "damage_vs_tuned", "damage_vs_mpc", "r3_to_r4", "chatter", "damage_reduction_vs_linear_pct", "life",
                                     "life_viol", "life_droops", "safety", "stability", "mpc")}, indent=0, default=float))
print(json.dumps(N["paired"], indent=0, default=float)); print(json.dumps(N["abl"], indent=0, default=float))
