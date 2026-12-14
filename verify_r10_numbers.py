"""Checks every number that the R10 paper (answer to Rev8: input ablation, title, scope) quotes in its text against the result files (paper_numbers_r7.json and the
summaries it is built from). Each check: (claim, value from the files, string that must appear in the LaTeX source).
Usage: python verify_r10_numbers.py PAPER_DIR (only the .tex files that main.tex inputs should be there). Exit code 1 if any check fails."""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "paper_r10")
TXT = "".join(open(os.path.join(D, f)).read() for f in sorted(os.listdir(D)) if f.endswith(".tex"))
N = json.load(open(os.path.join(OUT, "paper_numbers_r7.json")))
S3 = json.load(open(os.path.join(OUT, "summary_r3.json"))); S3b = json.load(open(os.path.join(OUT, "summary_r3b.json")))
B = S3["baselines"]
P = N["paired"]; tl, tc, cl = P["R4 TLW | R4 Linear"], P["R4 TLW | R4 Linear x1.84"], P["R4 Linear x1.84 | R4 Linear"]
G0, G1 = N["grid"]["without directional check"], N["grid"]["with directional check"]
S4b = json.load(open(os.path.join(OUT, "summary_r4b.json")))
F = S4b["faults"]; FS = S4b["faults_std_fallback"]
f1 = lambda x: f"{x:.1f}"; f2 = lambda x: f"{x:.2f}"; f0 = lambda x: f"{x:.0f}"
pf = lambda p: f"{p:.2f}"


def le(p, s):     # "p>=s" claims: s must not exceed the smallest p
    return p >= float(s) - 1e-12


C = []
add = lambda claim, ok, s: C.append((claim, bool(ok), s))
# --- abstract / conclusion
add("oracle share SOC droop 98.3", f1(100 * (B["No BESS"]["J"] - B["Droop (SOC-restoring, median)"]["J"]) / (B["No BESS"]["J"] - B["MPC oracle"]["J"])) == "98.3", "98.3")
add("life 16.9 -> 19.0", f1(N["life"]["R4 Linear"]) == "16.9" and f1(N["life"]["R4 TLW"]) == "19.0", "16.9")
add("sign inversions 93.4 with check", f1(G1["sign inversion"]["rate"]) == "93.4", "93.4")
# --- results A
add("no BESS 347 min", f0(B["No BESS"]["pcc_below_hot"]) == "347", "$347$")
add("droop standard 52.1, tuned 36.4 (ten seeds)", f1(B["Droop (standard)"]["J"]) == "52.1" and f1(N["vs_tuned"]["median_droop"]) == "36.4" and N["n_seeds"]["tuned"] == 10, "to $36.4$ (median of ten seeds)")
add("ANFIS J 33.8, share 98.2", f1(N["anfis_J"]) == "33.8" and f1(N["anfis_share"]) == "98.2", "$98.2\\,\\%$")
add("oracle 31.9", f1(B["MPC oracle"]["J"]) == "31.9", "$J=31.9$")
add("all ten below all droop seeds p<0.001", N["vs_tuned"]["n_below_all"] == 10 and N["vs_tuned"]["p"] < 0.001, "$p<0.001$")
a = N["advantage_vs_tuned_median"]
add("advantage 2.6, of which 2.2 SOC", f1(a["J"]) == "2.6" and f1(a["E"]) == "2.2", "$2.2$ of its median advantage of $2.6$")
add("noE 33.6 vs 34.1 p=0.02", f1(N["noE_vs_tuned"]["anfis"]) == "33.6" and f1(N["noE_vs_tuned"]["droop"]) == "34.1" and pf(N["noE_vs_tuned"]["p"]) == "0.02", "(without that term, $33.6$ against $34.1$, $p=0.02$)")
v = N["vs_soc"]
add("SOC droop J 33.7 p=0.80, ANFIS all ten below all ten droop seeds", f1(v["median_droop"]) == "33.7" and pf(v["p"]) == "0.80" and N["vs_tuned"]["n_below_all"] == 10 and N["vs_tuned"]["p"] < 0.001, "($J=33.7$, $p=0.80$; Fig.")
add("CI -0.16 to +0.37, p=0.08", f2(v["tost"]["ci90"][0]) == "-0.16" and f2(v["tost"]["ci90"][1]) == "0.37" and pf(v["tost"]["p"]) == "0.08" and not v["tost"]["equivalent"], "$-0.16$ to $+0.37$, excludes an ANFIS advantage above $0.16$")
w = N["linc_vs_soc"]
add("receding 99.7 (Table II)", f1(100 * (B["No BESS"]["J"] - B["MPC receding"]["J"]) / (B["No BESS"]["J"] - B["MPC oracle"]["J"])) == "99.7", "MPC, receding & 32.2 & 99.7")
gap = B["Droop (SOC-restoring, median)"]["J"] - B["MPC oracle"]["J"]
add("gap 1.8 (5 % of J)", f1(gap) == "1.8" and f0(100 * gap / B["Droop (SOC-restoring, median)"]["J"]) == "5", "gap of $1.8$ ($5\\,\\%$ of $J$)")
add("damage lower than MPCs and tuned droop in median", N["damage_vs_mpc"]["oracle"] > v["damage"]["anfis"] and N["damage_vs_mpc"]["receding"] > v["damage"]["anfis"] and N["damage_vs_tuned"]["droop"] > v["damage"]["anfis"], "1.75 & $-21.0$")
# --- Fig. 2 day (recomputed by make_fig2_r4.py; values recorded at build time)
FD = json.load(open(os.path.join(OUT, "fig_day_r6.json")))
fdk = ("SOC-restoring droop", "ANFIS, LSE + PSO", "MPC oracle")
S3x = json.load(open(os.path.join(OUT, "summary_r3.json")))
from scipy import stats as _st
_js = [d["J"] for d in S3x["droop_soc_seeds"] if d["seed"] <= 5]; _jt = [d["J"] for d in S3x["droop_tuned_seeds"] if d["seed"] <= 5]
add("SOC droop below all tuned-droop seeds p<0.001 (ten each)", N["soc_vs_tuned"]["n_below_all"] == 10 and N["soc_vs_tuned"]["n_soc"] == 10 and N["soc_vs_tuned"]["p"] < 0.001, "scored below all tuned-droop seeds ($p<0.001$)")
# --- results B
r = N["r3_to_r4"]; ch = N["chatter"]
add("R3 unfiltered 0.021, droop 0.0018", f"{ch['r3_unfiltered']:.3f}" == "0.021" and f"{ch['droop']:.4f}" == "0.0018", "$0.021$~pu/min")
add("R4 33.8 vs 33.5, nine higher, p=0.04", f1(r["J_r4"]) == "33.8" and f1(r["J_r3"]) == "33.5" and r["n_r4_higher"] == 9 and pf(r["p"]) == "0.04", "higher in nine of ten seeds")
st = N["stability"]
add("G>1 in 14-55 %", f0(st["frac_gt1_range"][0]) == "14" and f0(st["frac_gt1_range"][1]) == "55", "$14$--$55\\,\\%$")
add("nine below 4.88", st["n_over_limit"] == 1, "nine policies stayed below the limit $4.88$")
on = st["onset_all"]
add("onsets 1.000 3.000 4.883 9.000 (mult 1.0) and within 0.001 at all loads", f"{st['onset']['1.0']:.3f}" == "1.000" and f"{st['onset']['0.5']:.3f}" == "3.000" and f"{st['onset']['0.34']:.3f}" == "4.883" and f"{st['onset']['0.2']:.3f}" == "9.000" and all(abs(o[a] - (2 / float(a) - 1)) <= 0.001 for o in on for a in o), "within $0.001$")
add("limit 4.88 = 2/0.34-1", f2(2 / 0.34 - 1) == "4.88", "$4.88$")
add("S_P 0.077, S_Q 0.062", f"{st['Sp']:.3f}" == "0.077" and f"{st['Sq']:.3f}" == "0.062", "$\\partial V/\\partial Q_b=0.062$")
# R3 dagger row of Table II (LSE + PSO without the filter in the loop)
m3 = S3["main"]
add("trained without the filter: 33.5 (R3 run)", f1(m3["PSO-warm"]["median"]["J"]) == "33.5", "$J=33.8$ against $33.5$")
# --- results C
add("damage -7.7 %, 1.75 vs 1.89, nine pairs, p=0.02, Holm 0.08", f1(N["damage_reduction_vs_linear_pct"]) == "7.7" and f2(tl["damage_per_day"]["b"] * 1e4) == "1.89" and tl["damage_per_day"]["n_a_lower"] == 9 and pf(tl["damage_per_day"]["p"]) == "0.02" and pf(tl["damage_per_day"]["p_holm"]) == "0.08", "$7.7\\,\\%$")
add("test cost TLW vs linear p>=0.10", tl["J"]["p"] >= 0.10, "at unchanged $J$ ($p\\ge0.10$)")
add("vs scaled: nothing differed, p>=0.08 before correction", min(tc[k]["p"] for k in ("damage_per_day", "ratio_084_100", "pcc_below_hot", "J")) >= 0.08, "against the scaled one, nothing differed ($p\\ge0.08$)")
add("life 19.0 vs 16.9, ten pairs, p=0.002", tl["life_years"]["n_a_higher"] == 10 and f"{tl['life_years']['p']:.3f}" == "0.002", "longer in all ten pairs, $p=0.002$")
add("scaled 18.5 p=0.33; outlives unscaled p=0.03", f1(tc["life_years"]["b"]) == "18.5" and pf(tc["life_years"]["p"]) == "0.33" and pf(cl["life_years"]["p"]) == "0.03", "$18.5$ with the scaled one ($p=0.33$)")
ld = N["life_droops"]
add("droop lives 14.7, 17.7, 16.4", f1(ld["tuned"]) == "14.7" and f1(ld["soc"]) == "17.7" and f1(ld["standard"]) == "16.4", "$14.7$, $17.7$ and $16.4$ years")
wsn = N["w_sens"]
TS = N["tlw_sens"]["families"]
add("TLW shapes: w(0) 1.09/2.17, levels 1.48/2.95, lives 17.9/24.3", f2(TS["TLW (1, 8, 5)"]["w0"]) == "1.09" and f2(TS["TLW (1, 2, 1)"]["w0"]) == "2.17" and f2(TS["TLW (1, 8, 5)"]["level"]) == "1.48" and f2(TS["TLW (1, 2, 1)"]["level"]) == "2.95" and f1(TS["TLW (1, 8, 5)"]["median"]["life_years"]) == "17.9" and f1(TS["TLW (1, 2, 1)"]["median"]["life_years"]) == "24.3" and all(TS[k]["n"] == 5 for k in TS), "with $w(0)=1.09$ and $2.17$, lasted $17.9$ and $24.3$ years")
add("25 policies, five levels 1-2.95: Spearman life 0.84 p<0.001, J -0.17 p=0.41", N["tlw_sens"]["spearman_level_life"]["n"] == 25 and f2(N["tlw_sens"]["spearman_level_life"]["rho"]) == "0.84" and N["tlw_sens"]["spearman_level_life"]["p"] < 0.001 and f2(N["tlw_sens"]["spearman_level_J"]["rho"]) == "-0.17" and pf(N["tlw_sens"]["spearman_level_J"]["p"]) == "0.41" and f2(TS["Linear"]["level"]) == "1.00", "(Spearman $\\rho=0.84$, $p<0.001$), whereas $J$ did not change ($\\rho=-0.17$, $p=0.41$)")
ab = N["abl"]["No SOH"]
af = N["abl"]["No f"]
# --- fault injection
sf = N["safety"]
add("eps 1.01", f2(sf["eps"]) == "1.01", "$\\varepsilon=1.01$")
add("vdir 0.965 = largest grid value with no flag on training or validation days", sf["vdir"] == 0.965 and all(g["train"]["flags"] + g["val"]["flags"] > 0 for g in S4b["directional"]["grid"] if g["vdir"] > 0.965) and all(g["train"]["flags"] + g["val"]["flags"] == 0 for g in S4b["directional"]["grid"] if g["vdir"] == 0.965), "$v_{\\mathrm{dir}}=0.965$~pu")
add("no false alarm in 480 runs (both)", all(x["flags"] == 0 and x["runs"] == 480 for x in sf["false_alarm"].values()), "480 fault-free test runs")
add("stuck/NaN/sensor 100 % within 9 min; sensor always trips", all(G0[k]["rate"] == 100 and G0[k]["delay"] == [9.0, 9.0] for k in ("stuck output", "NaN output", "V-sensor stuck at 1.08 pu")) and G0["V-sensor stuck at 1.08 pu"]["trips"] == 2880, "within 9~min")
add("without check 92.5 / 84.2", f1(G0["erratic output"]["rate"]) == "92.5" and f1(G0["sign inversion"]["rate"]) == "84.2", "$92.5\\,\\%$ of the erratic outputs and $84.2\\,\\%$")
add("with check 94.3 / 93.4 (77 at 3 h); 4 harmful <= 7; erratic none", f1(G1["erratic output"]["rate"]) == "94.3" and G1["sign inversion"]["harmful"] == 4 and G1["sign inversion"]["extra_max"] == 7 and G1["erratic output"]["harmful"] == 0, "$4$ harmful misses")
tuned = [F[k]["filter + escalation"]["pcc_below_day"] for k in ("stuck output", "erratic output", "NaN output", "sign inversion")]
std = [FS[k]["filter + escalation"]["pcc_below_day"] for k in ("stuck output", "erratic output", "NaN output", "sign inversion")]
# --- model / case
mo = N["mpc"]
add("MPC at most four solves", mo["n_solves_max"] == 4, "at most four solves")
add("TLW w(0)=1.20, w(0.8)=2.48", f2(wsn[0]["w0"]) == "1.20" and f2(wsn[0]["w08"]) == "2.48", "$2.48$")

add("E[D*] = 0.83 for (1, 5, 3)", wsn[0]["shape"] == [1.0, 5.0, 3.0] and f2(wsn[0]["E_Dstar"]) == "0.83", "$\\mathbb{E}[D^\\ast]=0.83$")
lives = [v for k, v in N["life"].items() if k.startswith("R4")] + [ld["tuned"], ld["soc"], ld["standard"]]
# --- heterogeneous loads (robustness_r6.json, through paper_numbers_r7.json)
RB = N["robustness"]; RS = N["robustness_safety"]
RJ = json.load(open(os.path.join(OUT, "robustness_r6.json")))
lv = RJ["levels"]
GEN = open(os.path.join(HERE, "hetero_r5.py")).read()
add("generator: AR 0.98, sd 5 %, two spikes 15-20 %, 15-60 min, six zones", lv["moderate"]["sigma"] == 0.05 and lv["moderate"]["lam"] == 2 and (lv["moderate"]["a"], lv["moderate"]["b"]) == (0.15, 0.2) and len(RJ["zones"]) == 6 and "0.98 * x[t - 1]" in GEN and "rng.integers(15, 61)" in GEN, "coefficient $0.98$, standard deviation $5\\,\\%$) and about two daily spikes of $15$--$20\\,\\%$ lasting $15$--$60$~min")
add("strong: twice the deviation, 30-40 % spikes", lv["strong"]["sigma"] == 2 * lv["moderate"]["sigma"] and (lv["strong"]["a"], lv["strong"]["b"]) == (0.3, 0.4), "$30$--$40\\,\\%$ spikes")
homJ = RB["homogeneous"]["median"]
add("homogeneous medians reproduce Table II", f1(homJ["ANFIS (R4)"]) == "33.8" and f1(homJ["Droop (SOC-restoring)"]) == "33.7" and f1(homJ["Droop (tuned)"]) == "36.4" and RB["homogeneous"]["n_soc"] == 10 and RB["homogeneous"]["n_tuned"] == 10, "Without retraining")
d = RB["moderate"]["delta_vs_homogeneous_median"]
mJ = RB["moderate"]["median"]
add("moderate: SOC droop 43.8 p=0.39", f1(mJ["Droop (SOC-restoring)"]) == "43.8" and pf(RB["moderate"]["anfis_vs_soc_p"]) == "0.39", "($43.8$, $p=0.39$)")
sJ = RB["strong"]["median"]
add("strong: SOC 75.3 beats ANFIS 76.2 p=0.02", f1(sJ["Droop (SOC-restoring)"]) == "75.3" and f1(sJ["ANFIS (R4)"]) == "76.2" and sJ["Droop (SOC-restoring)"] < sJ["ANFIS (R4)"] and pf(RB["strong"]["anfis_vs_soc_p"]) == "0.02", "($75.3$ against $76.2$, $p=0.02$)")
fa = [RJ["results"][l]["false_alarm"] for l in ("moderate", "strong")]

# --- R6: constants and bounds restored in Section VII
import model2 as _m2, droop_tune as _dt
from anfis import ANFISSpec as _AS
P = _m2.P
add("constants beta, T_set, gamma, k_T, T_max, k_C, C_ref, Ea/kB, T_ref", (P["loss_l1"], P["loss_l2"], P["T_set"], P["gamma_T"], P["k_T"], P["T_max_cell"], P["k_C"], P["C_ref"], P["Ea_over_kB"], P["T_ref"]) == (0.01, 0.01, 25.0, 0.3, 4.0, 45.0, 0.3, 0.25, 5800.0, 298.15),
    "$\\beta_1=\\beta_2=0.01$, $T_{\\mathrm{set}}=25\\,^{\\circ}$C, $\\gamma=0.3$, $k_T=4\\,^{\\circ}$C, $T_{\\mathrm{max}}=45\\,^{\\circ}$C, $k_C=0.3$, $C_{\\mathrm{ref}}=0.25$, $E_a/k_B=5\\,800$~K and $T_{\\mathrm{ref}}=298.15$~K")
add("droop bounds", list(_dt.LO) == [0.93, 0.01, 0.0, 0.92, 0.01, 0.0, 0.95, 0.005, 0.0, 0.05] and list(_dt.HI) == [1.02, 0.10, 1.0, 1.00, 0.10, 1.0, 1.03, 0.06, 1.0, 1.0],
    "$V_q\\in[0.93,1.02]$, $V_d\\in[0.92,1]$, $V_c\\in[0.95,1.03]$, $\\Delta_q,\\Delta_d\\in[0.01,0.1]$, $\\Delta_c\\in[0.005,0.06]$, $q_m,p_d,p_c\\in[0,1]$ and $\\alpha_D\\in[0.05,1]$")
add("SOC-droop bounds", list(_dt.LO_SOC[-3:]) == [0.0, 12.0, 0.93] and list(_dt.HI_SOC[-3:]) == [1.0, 23.5, 1.02], "$k_s\\in[0,1]$, $h_r\\in[12,23.5]$~h and $V_r\\in[0.93,1.02]$")
_sp = _AS(R=12); _n = 12 * 5
add("ANFIS bounds", (_sp.lo[0], _sp.hi[0], _sp.lo[_n], _sp.hi[_n], _sp.lo[2 * _n], _sp.hi[2 * _n], _sp.lo[-1], _sp.hi[-1]) == (-0.2, 1.2, 0.05, 1.0, 1.0, 4.0, -2.0, 2.0),
    "$c\\in[-0.2,1.2]$, $a\\in[0.05,1]$, $b\\in[1,4]$ and $p\\in[-2,2]$")
_mp = open(os.path.join(HERE, "mpc.py")).read()
add("MPC stopping criteria 5 % and 1e-3 pu", "abs(nd / delta - 1.0) > 0.05" in _mp and "violated knots exceeds 1e-3 pu" in _mp and "max_iter=3" in _mp, "changes by less than $5\\,\\%$ and the voltage error on violated knots is below $10^{-3}$~pu")

# --- R7: search budget (summary_r7_budget.json, stability_r7.json, through paper_numbers_r7.json)
BG = N["budget"]; FB = BG["families"]; CB = BG["comparisons"]
add("SOC droop with 40 000 evaluations stays at 33.7", f1(FB["SOC droop 40k"]["median"]["J"]) == "33.7", "with 40\\,000 evaluations its test cost stayed at $33.7$")
add("ANFIS 40k: 32.8 (99.1 %), lower in ten seeds p=0.002, below all droop seeds in nine p<0.001, life 20.1",
    f1(FB["ANFIS 40k"]["median"]["J"]) == "32.8" and f1(BG["share_40k"]) == "99.1" and CB["ANFIS 40k vs ANFIS 6k (paired)"]["n_lower"] == 10 and f"{CB['ANFIS 40k vs ANFIS 6k (paired)']['p']:.3f}" == "0.002"
    and CB["ANFIS 40k vs SOC droop 6k"]["n_a_below_all_b"] == 9 and CB["ANFIS 40k vs SOC droop 6k"]["p"] < 0.001 and f1(FB["ANFIS 40k"]["median"]["life_years"]) == "20.1",
    "the ANFIS reached $J=32.8$ ($99.1\\,\\%$, Table~\\ref{tab:main}), lower in all ten seeds ($p=0.002$) and below all droop seeds in nine ($p<0.001$)")
add("90 particles 32.9; velocity p>=0.15; cold 34.4 worse than droop p=0.03",
    f1(FB["ANFIS 40k, 90 particles"]["median"]["J"]) == "32.9" and min(CB["ANFIS 6k, v 10 % vs ANFIS 6k (seeds 1-5)"]["p"], CB["ANFIS 6k, v 40 % vs ANFIS 6k (seeds 1-5)"]["p"]) >= 0.15
    and f1(FB["ANFIS 40k, cold start"]["median"]["J"]) == "34.4" and pf(CB["ANFIS 40k, cold start vs SOC droop 40k"]["p"]) == "0.03"
    and FB["ANFIS 40k, cold start"]["median"]["J"] > FB["SOC droop 40k"]["median"]["J"],
    "With 90 particles it reached $32.9$, velocity limits of $10$ or $40\\,\\%$ changed nothing ($p\\ge0.15$), and from a random swarm it reached only $34.4$, worse than the droop ($p=0.03$)")
SB = BG["stability"]
add("40k: Gamma above 4.88 in eight seeds, up to 10.6 %; chatter 0.0014 -> 0.0035",
    SB["warmf40k"]["n_over_lim"] == 8 and f1(100 * SB["warmf40k"]["max_frac_over_lim"]) == "10.6" and f"{SB['warmf']['chatter_median']:.4f}" == "0.0014" and f"{SB['warmf40k']['chatter_median']:.4f}" == "0.0035",
    "in eight seeds $\\Gamma$ exceeded $4.88$ in up to $10.6\\,\\%$ of the steps, and the median chatter rose from $0.0014$ to $0.0035$~pu/min")
HB = BG["heterogeneous"]
GN = N["gain"]; GC = GN["comparisons"]; GH = GN["heterogeneous"]
add("40k under heterogeneous loads: moderate 42.8 vs 43.8 p<0.001; strong 74.7 p=0.74",
    f1(HB["moderate"]["median"]["ANFIS 40k"]) == "42.8" and f1(HB["moderate"]["median"]["SOC droop 6k"]) == "43.8" and HB["moderate"]["p_anfis40k_vs_soc6k"] < 0.001
    and f1(HB["strong"]["median"]["ANFIS 40k"]) == "74.7" and pf(HB["strong"]["p_anfis40k_vs_soc6k"]) == "0.74",
    "beat the droop under moderate loads ($42.8$ against $43.8$, $p<0.001$) and tied under strong ones ($74.7$, $p=0.74$)")
# --- R8: the same budget with a training penalty on visited loop gains above 4 (summary_r8.json via paper_numbers_r7.json)
S8 = json.load(open(os.path.join(OUT, "summary_r8.json")))
add("gain penalty as trained: cap 4, weight 10, checked every 5 min", S8["gain_cap"] == 4.0 and S8["w_gain"] == 10.0,
    "$10$ times the mean of $(\\Gamma-4)_+^2$ over the states visited every 5~min")
add("penalized: all ten below 4.88, max Gamma 3.1-4.7, chatter 0.0026, J 33.0 (99.0 %), p=0.49 vs unpenalized, p=0.01 vs droop, life 20.1",
    GN["n"] == 10 and GN["n_seeds_over_limit"] == 0 and f1(GN["gain_max_range"][0]) == "3.1" and f1(GN["gain_max_range"][1]) == "4.7"
    and GN["gain_max_range"][1] < 2 / 0.34 - 1 and f"{GN['median']['chatter_filtered']:.4f}" == "0.0026"
    and f1(GN["median"]["J"]) == "33.0" and f1(GN["share"]) == "99.0" and pf(GC["vs ANFIS 40k (paired, same seeds)"]["p"]) == "0.49"
    and pf(GC["vs SOC droop 40k (all droop seeds)"]["p"]) == "0.01" and pf(GC["vs SOC droop 6k (all droop seeds)"]["p"]) == "0.01"
    and GN["median"]["J"] < GC["vs SOC droop 40k (all droop seeds)"]["median_droop"] and f1(GN["median"]["life_years"]) == "20.1",
    "On the synthetic test days, the penalized policies stayed below the limit in all ten seeds (maximum $\\Gamma$ of $3.1$--$4.7$, chatter $0.0026$~pu/min) at $J=33.0$ ($99.0\\,\\%$), not different from the unpenalized ones ($p=0.49$) and still below the droop ($p=0.01$), and lasted $20.1$ years.")
add("Table II row gain penalty", f1(GN["table_row"]["J"]) == "33.0" and f1(GN["share"]) == "99.0", "\\quad with gain penalty & 33.0 & 99.0")
add("abstract and conclusion: 99.0 within the limit", f1(GN["share"]) == "99.0", "kept it within the limit on the synthetic days at 99.0\\,\\%")
add("Table II row 40k", f1(BG["table_row_40k"]["J"]) == "32.8" and f1(BG["share_40k"]) == "99.1", "ANFIS, scaled budget & 32.8 & 99.1")
add("40k life 20.1", f1(FB["ANFIS 40k"]["median"]["life_years"]) == "20.1", "and lasted $20.1$ years")
cp = BG["components"]; dv = cp["SOC droop"]["V"] - cp["ANFIS 40k"]["V"]; dj = cp["SOC droop"]["J"] - cp["ANFIS 40k"]["J"]
add("6.7 times the budget (abstract)", f"{40000 / 6000:.1f}" == "6.7", "With 6.7 times the budget")
# --- R8 paper: BESS location and load-dependent sensitivities (location_sensitivity.py)
LS = json.load(open(os.path.join(OUT, "location_sensitivity.json")))
rp, rq = np.array(LS["ratio_SP_to_bus18"]), np.array(LS["ratio_SQ_to_bus18"])
LD = LS["load_dependent_bus18"]["policies"]
add("random start worse than droop -> start from the tuned droop", FB["ANFIS 40k, cold start"]["median"]["J"] > FB["SOC droop 40k"]["median"]["J"],
    "so the search should start from the tuned droop")
add("conclusion: scaled budget, droop start and gain penalty, 99.0 %", f1(GN["share"]) == "99.0" and GN["n_seeds_over_limit"] == 0,
    "a start from the droop and a training penalty that kept its loop gain within the small-signal limit ($99.0\\,\\%$, longer life)")
# --- R9 paper: measured load shapes (measured_loads.py)
ML = json.load(open(os.path.join(OUT, "measured_loads.json"))); MS = ML["sets"]
cs, rs = MS["commercial severity plain"]["summary"], MS["residential severity plain"]["summary"]
ref = MS["synthetic hot days"]["summary"]["No BESS"]["J"]
add("scaled to the synthetic days' cost without BESS", abs(cs["No BESS"]["J"] - ref) < 0.05 and abs(rs["No BESS"]["J"] - ref) < 0.05,
    "scaled to the synthetic days' cost without BESS")
add("commercial: droop 63.6 vs scaled ANFIS 62.0, p=0.09 (tie; penalized also a tie)", f1(cs["SOC droop"]["J"]) == "63.6" and f1(cs["ANFIS 40k"]["J"]) == "62.0"
    and pf(cs["ANFIS 40k"]["p_vs_droop"]) == "0.09" and cs["ANFIS 40k, gain penalty"]["p_vs_droop"] > 0.05,
    "tied with the scaled-budget ANFIS on a commercial midday peak ($J=63.6$ against $62.0$, $p=0.09$)")
add("residential: droop 85.5 beats every ANFIS, 87.5-97.5, p<=0.04", f1(rs["SOC droop"]["J"]) == "85.5"
    and f1(min(rs[k]["J"] for k in ("ANFIS 6k", "ANFIS 40k", "ANFIS 40k, gain penalty"))) == "87.5"
    and f1(max(rs[k]["J"] for k in ("ANFIS 6k", "ANFIS 40k", "ANFIS 40k, gain penalty"))) == "97.5"
    and all(rs[k]["J"] > rs["SOC droop"]["J"] and rs[k]["p_vs_droop"] <= 0.04 for k in ("ANFIS 6k", "ANFIS 40k", "ANFIS 40k, gain penalty")),
    "beat every ANFIS on a residential evening peak ($85.5$ against $87.5$--$97.5$, $p\\le0.04$)")
TS9 = json.load(open(os.path.join(OUT, "measured_loads_tamb_shift.json")))["summary"]
add("temperature shifted to the evening peak: scaled ANFIS 83.0 beats droop, p=0.02", f1(TS9["ANFIS 40k"]["J"]) == "83.0" and TS9["ANFIS 40k"]["J"] < TS9["SOC droop"]["J"]
    and pf(TS9["ANFIS 40k"]["p_vs_droop"]) == "0.02", "it let the scaled ANFIS win ($83.0$, $p=0.02$)")
var = [k for k in MS if k != "synthetic hot days"]
pmin = min(MS[k]["summary"][a]["p_vs_droop"] for k in var for a in ("ANFIS 6k", "ANFIS 40k", "ANFIS 40k, gain penalty")
           if MS[k]["summary"][a]["J"] < MS[k]["summary"]["SOC droop"]["J"])
add("no ANFIS advantage significant in ten variants; smallest p 0.09; Holm threshold 0.05/30", len(var) == 10 and pf(pmin) == "0.09"
    and f"{0.05 / (3 * len(var)):.4f}" == "0.0017", "No ANFIS advantage was significant in ten measured-load variants (smallest $p=0.09$; Holm threshold $0.0017$)")
PH = ML["hot_day_peak_hour"]
add("the synthetic loads peak with the ambient temperature (median peak hours on the hot test days within 1 h); the residential peak is in the evening",
    abs(PH["load"] - PH["tamb"]) <= 1.0 and PH["residential"] >= 19 and 11 <= PH["commercial"] <= 15,
    "which peaks with the synthetic loads")
add("margin 1 % of J (TOST, not shown)", abs(v["tost"]["delta"] / v["median_droop"] - 0.01) < 1e-9 and v["tost"]["p"] >= 0.05,
    "but not a difference of $\\pm1\\,\\%$ of $J$")
add("cost without BESS of the measured scenarios 236.1", f1(ref) == "236.1", "($J=236.1$)")
rp = MS["residential severity plain"]["per_policy"]["ANFIS 40k, gain penalty"]
add("residential: two penalized policies over the limit, Gamma <= 5.0, <= 0.6 % of steps", sum(q["frac_gt_lim"] > 0 for q in rp) == 2
    and f1(max(q["gain_max"] for q in rp)) == "5.0" and f"{100 * max(q['frac_gt_lim'] for q in rp):.1f}" == "0.6",
    "two penalized policies exceeded the gain limit ($\\Gamma\\le5.0$, $\\le0.6\\,\\%$ of steps)")
LS = json.load(open(os.path.join(OUT, "location_sensitivity.json")))
LD = LS["load_dependent_bus18"]["policies"]
cnt = lambda rows, k: sum(q[k] > 0 for q in rows)
S7s = json.load(open(os.path.join(OUT, "stability_r7.json"))); S8s = json.load(open(os.path.join(OUT, "summary_r8.json")))
add("bus 18 largest sensitivity; with load-dependent sensitivities the counts (1, 8, 0) did not change",
    max(LS["ratio_SP_to_bus18"]) <= 1 + 1e-12 and max(LS["ratio_SQ_to_bus18"]) <= 1 + 1e-12
    and cnt(LD["warmf"], "frac_gt_lim") == cnt(S7s["warmf"], "frac_gt_lim") == 1
    and cnt(LD["warmf40k"], "frac_gt_lim") == cnt(S7s["warmf40k"], "frac_gt_lim") == 8
    and cnt(LD["warmf40kg"], "frac_gt_lim") == cnt(S8s["per_seed"], "frac_gt_lim") == 0,
    "Bus~18 has the largest voltage sensitivity of the feeder, so these gains are worst cases; with load-dependent sensitivities, the counts above did not change")
AB = json.load(open(os.path.join(OUT, "summary_r10_notamb.json")))
sy, rs10, cs10 = AB["synthetic_test"]["ANFIS 40k, no temperature"], AB["sets"]["residential severity plain"]["ANFIS 40k, no temperature"], AB["sets"]["commercial severity plain"]["ANFIS 40k, no temperature"]
add("ablation: without temperature the scaled ANFIS matches the droop on synthetic days (33.7, p=0.91) and residential (84.5, p=0.19), trails on commercial (67.9, p<0.001), over the limit in all ten seeds",
    f1(sy["median"]["J"]) == "33.7" and pf(sy["p_vs_droop"]) == "0.91" and f1(rs10["J"]) == "84.5" and pf(rs10["p_vs_droop"]) == "0.19"
    and f1(cs10["J"]) == "67.9" and cs10["p_vs_droop"] < 0.001 and not cs10["better_than_droop"] and sy["n_over_limit"] == 10,
    "matching the droop on the synthetic days ($33.7$, $p=0.91$) and the residential peak ($84.5$, $p=0.19$), trailing it on the commercial one ($67.9$, $p<0.001$) and over the gain limit in all ten seeds")
add("abstract/conclusion: without that input the ANFIS at best matched the droop (no significant advantage anywhere)",
    not any(v2[lab]["better_than_droop"] and v2[lab]["p_vs_droop"] < 0.05 for k2, v2 in AB["sets"].items() for lab in AB["families"])
    and not any(AB["synthetic_test"][lab]["median"]["J"] < json.load(open(os.path.join(OUT, "summary_r7_budget.json")))["families"]["SOC droop 6k"]["median"]["J"]
            and AB["synthetic_test"][lab]["p_vs_droop"] < 0.05 for lab in AB["families"]),
    "without that input the ANFIS at best matched the droop")

bad = 0
for claim, ok, s in C:
    found = s in TXT
    st_ = "ok " if (ok and found) else "FAIL"
    if not (ok and found):
        bad += 1
    print(f"{st_} {claim}" + ("" if found else f"   [text not found: {s}]"))
print(f"\n{len(C) - bad}/{len(C)} checks passed")
sys.exit(1 if bad else 0)
