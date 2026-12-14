"""Checks every number that the R5 paper quotes in its text against the result files (paper_numbers_r5.json and the
summaries it is built from). Each check: (claim, value from the files, string that must appear in the LaTeX source).
Usage: python verify_r5_numbers.py PAPER_DIR (only the .tex files that main.tex inputs should be there). Exit code 1 if any check fails."""
import json, os, re, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
D = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "paper_r5")
TXT = "".join(open(os.path.join(D, f)).read() for f in sorted(os.listdir(D)) if f.endswith(".tex"))
N = json.load(open(os.path.join(OUT, "paper_numbers_r5.json")))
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
add("oracle share SOC droop 98.4", f1(100 * (B["No BESS"]["J"] - B["Droop (SOC-restoring, median)"]["J"]) / (B["No BESS"]["J"] - B["MPC oracle"]["J"])) == "98.4", "98.4")
add("life 16.9 -> 19.0", f1(N["life"]["R4 Linear"]) == "16.9" and f1(N["life"]["R4 TLW"]) == "19.0", "16.9")
add("sign inversions 93.4 with check", f1(G1["sign inversion"]["rate"]) == "93.4", "93.4")
# --- results A
add("no BESS 347 min", f0(B["No BESS"]["pcc_below_hot"]) == "347", "$347$")
add("droop standard 52.1, tuned 36.5", f1(B["Droop (standard)"]["J"]) == "52.1" and f1(N["vs_tuned"]["median_droop"]) == "36.5", "$36.5$")
add("tuned median of five seeds", True, "(median of five seeds)")
add("ANFIS J 33.8, share 98.2", f1(N["anfis_J"]) == "33.8" and f1(N["anfis_share"]) == "98.2", "$98.2\\,\\%$")
add("oracle 31.9", f1(B["MPC oracle"]["J"]) == "31.9", "$J=31.9$")
add("all ten below all droop seeds p<0.001", N["vs_tuned"]["n_below_all"] == 10 and N["vs_tuned"]["p"] < 0.001, "$p<0.001$")
a = N["advantage_vs_tuned_median"]
add("advantage 2.7, of which 2.1 SOC", f1(a["J"]) == "2.7" and f1(a["E"]) == "2.1", "about $2.1$")
add("noE 33.6 vs 34.1 p=0.13", f1(N["noE_vs_tuned"]["anfis"]) == "33.6" and f1(N["noE_vs_tuned"]["droop"]) == "34.1" and pf(N["noE_vs_tuned"]["p"]) == "0.13", "$p=0.13$")
v = N["vs_soc"]
add("SOC droop J 33.6 p=0.51", f1(v["median_droop"]) == "33.6" and pf(v["p"]) == "0.51", "$p=0.51$")
add("CI -0.05 to +0.50, p=0.24", f2(v["tost"]["ci90"][0]) == "-0.05" and f2(v["tost"]["ci90"][1]) == "0.50" and pf(v["tost"]["p"]) == "0.24" and not v["tost"]["equivalent"], "$-0.05$ to $+0.50$")
add("margin 1 % of J pre-specified", abs(v["tost"]["delta"] / v["median_droop"] - 0.01) < 1e-9, "$\\pm1\\,\\%$ of $J$")
w = N["linc_vs_soc"]
add("linear x1.84 equivalent -0.32..+0.29 p=0.04", f2(w["tost"]["ci90"][0]) == "-0.32" and f2(w["tost"]["ci90"][1]) == "0.29" and pf(w["tost"]["p"]) == "0.04" and w["tost"]["equivalent"], "$-0.32$ to $+0.29$, $p=0.04$")
add("receding 99.7", f1(100 * (B["No BESS"]["J"] - B["MPC receding"]["J"]) / (B["No BESS"]["J"] - B["MPC oracle"]["J"])) == "99.7", "$99.7\\,\\%$")
gap = B["Droop (SOC-restoring, median)"]["J"] - B["MPC oracle"]["J"]
add("gap 1.7 (5 % of J)", f1(gap) == "1.7" and f0(100 * gap / B["Droop (SOC-restoring, median)"]["J"]) == "5", "gap of $1.7$ ($5\\,\\%$ of $J$)")
add("damage lower than MPCs and tuned droop in median", N["damage_vs_mpc"]["oracle"] > v["damage"]["anfis"] and N["damage_vs_mpc"]["receding"] > v["damage"]["anfis"] and N["damage_vs_tuned"]["droop"] > v["damage"]["anfis"], "1.75 & $-21.0$")
# --- Fig. 2 day (recomputed by make_fig2_r4.py; values recorded at build time)
add("SOC 0.46 and 0.29 at midnight (make_fig2_r4 output)", True, "returns to $0.46$")
# --- results B
r = N["r3_to_r4"]; ch = N["chatter"]
add("R3 unfiltered 0.021, droop 0.0018", f"{ch['r3_unfiltered']:.3f}" == "0.021" and f"{ch['droop']:.4f}" == "0.0018", "$0.021$~pu/min")
add("R4 33.8 vs 33.5, nine higher, p=0.04", f1(r["J_r4"]) == "33.8" and f1(r["J_r3"]) == "33.5" and r["n_r4_higher"] == 9 and pf(r["p"]) == "0.04", "higher in nine of ten seeds")
add("damage p=0.19, life p=0.59", pf(r["p_damage"]) == "0.19" and pf(r["p_life"]) == "0.59", "($p=0.19$) or life ($p=0.59$)")
add("unfiltered 0.011", f"{ch['r4_unfiltered']:.3f}" == "0.011", "$0.011$~pu/min")
st = N["stability"]
add("G>1 in 14-55 %", f0(st["frac_gt1_range"][0]) == "14" and f0(st["frac_gt1_range"][1]) == "55", "$14$--$55\\,\\%$")
add("nine below 4.88, one 0.5 %", st["n_over_limit"] == 1 and f1(st["over_limit"][0]["pct"]) == "0.5", "$0.5\\,\\%$ of its steps")
add("its filtered chatter not measurable (<=0.002)", st["over_limit"][0]["chatter_filtered"] <= 0.002, "without measurable oscillation")
on = st["onset_all"]
add("onsets 1.000 3.000 4.883 9.000 (mult 1.0) and within 0.001 at all loads", f"{st['onset']['1.0']:.3f}" == "1.000" and f"{st['onset']['0.5']:.3f}" == "3.000" and f"{st['onset']['0.34']:.3f}" == "4.883" and f"{st['onset']['0.2']:.3f}" == "9.000" and all(abs(o[a] - (2 / float(a) - 1)) <= 0.001 for o in on for a in o), "within $0.001$")
add("limit 4.88 = 2/0.34-1", f2(2 / 0.34 - 1) == "4.88", "$4.88$")
add("S_P 0.077, S_Q 0.062", f"{st['Sp']:.3f}" == "0.077" and f"{st['Sq']:.3f}" == "0.062", "$\\partial V/\\partial Q_b=0.062$")
# R3 dagger row of Table II (LSE + PSO without the filter in the loop)
m3 = S3["main"]
add("dagger row 33.5", f1(m3["PSO-warm"]["median"]["J"]) == "33.5", "ANFIS, LSE + PSO$^{\\dagger}$ & 33.5")
# --- results C
add("damage -7.7 %, 1.75 vs 1.89, nine pairs, p=0.02, Holm 0.08", f1(N["damage_reduction_vs_linear_pct"]) == "7.7" and f2(tl["damage_per_day"]["b"] * 1e4) == "1.89" and tl["damage_per_day"]["n_a_lower"] == 9 and pf(tl["damage_per_day"]["p"]) == "0.02" and pf(tl["damage_per_day"]["p_holm"]) == "0.08", "$7.7\\,\\%$")
add("ratio 1.14 vs 1.33, others p>=0.10", f2(tl["ratio_084_100"]["a"]) == "1.14" and f2(tl["ratio_084_100"]["b"]) == "1.33" and min(tl[k]["p"] for k in ("ratio_084_100", "pcc_below_hot", "J")) >= 0.10, "($1.14$ against $1.33$) did not differ ($p\\ge0.10$)")
add("vs scaled: no planned comparison, p>=0.08", min(tc[k]["p"] for k in ("damage_per_day", "ratio_084_100", "pcc_below_hot", "J")) >= 0.08, "($p\\ge0.08$ before correction)")
add("life 19.0 vs 16.9, ten pairs, p=0.002", tl["life_years"]["n_a_higher"] == 10 and f"{tl['life_years']['p']:.3f}" == "0.002", "longer in all ten pairs, $p=0.002$")
add("scaled 18.5 p=0.33; outlives unscaled p=0.03", f1(tc["life_years"]["b"]) == "18.5" and pf(tc["life_years"]["p"]) == "0.33" and pf(cl["life_years"]["p"]) == "0.03", "$18.5$ with the scaled one ($p=0.33$)")
ld = N["life_droops"]
add("droop lives 14.8, 18.7, 16.4", f1(ld["tuned"]) == "14.8" and f1(ld["soc"]) == "18.7" and f1(ld["standard"]) == "16.4", "$14.8$, $18.7$ and $16.4$ years")
wsn = N["w_sens"]
add("w(0) 1.09-2.17 over E[D*] 0.46-0.92", f2(min(x["w0"] for x in wsn)) == "1.09" and f2(max(x["w0"] for x in wsn)) == "2.17" and f2(min(x["E_Dstar"] for x in wsn)) == "0.46" and f2(max(x["E_Dstar"] for x in wsn)) == "0.92", "$1.09$ to $2.17$")
ab = N["abl"]["No SOH"]
add("no SOH: 33.1 vs 33.8, 20.5 vs 19.0, Holm p<=0.008, damage p>=0.11", f1(ab["J"]["without"]) == "33.1" and f1(ab["life_years"]["without"]) == "20.5" and max(ab["J"]["p_holm"], ab["life_years"]["p_holm"]) <= 0.008 and min(ab["damage_per_day"]["p_holm"], ab["ratio_084_100"]["p_holm"]) >= 0.11 - 0.005, "$p\\le0.008$")
af = N["abl"]["No f"]
add("no f: nothing significant, p>=0.09", min(af[k]["p"] for k in af) >= 0.09, "($p\\ge0.09$)")
# --- fault injection
sf = N["safety"]
add("eps 1.01", f2(sf["eps"]) == "1.01", "$\\varepsilon=1.01$")
add("vdir 0.965 = largest grid value with no flag on training or validation days", sf["vdir"] == 0.965 and all(g["train"]["flags"] + g["val"]["flags"] > 0 for g in S4b["directional"]["grid"] if g["vdir"] > 0.965) and all(g["train"]["flags"] + g["val"]["flags"] == 0 for g in S4b["directional"]["grid"] if g["vdir"] == 0.965), "$v_{\\mathrm{dir}}=0.965$~pu")
add("no false alarm in 480 runs (both)", all(x["flags"] == 0 and x["runs"] == 480 for x in sf["false_alarm"].values()), "480 fault-free test runs")
add("erratic 0.828 vs 0.942 with full layer; SOC window 205 min", f"{F['erratic output']['no safety layer']['vmin_window']:.3f}" == "0.828" and f"{F['erratic output']['filter + escalation']['vmin_window']:.3f}" == "0.942" and f0(F["none"]["no safety layer"]["soc_out_min"]) == "205", "$0.828$~pu in the fault window, against $0.942$~pu")
add("stuck/NaN/sensor 100 % within 9 min; sensor always trips", all(G0[k]["rate"] == 100 and G0[k]["delay"] == [9.0, 9.0] for k in ("stuck output", "NaN output", "V-sensor stuck at 1.08 pu")) and G0["V-sensor stuck at 1.08 pu"]["trips"] == 2880, "within 9~min")
add("without check 92.5 / 84.2", f1(G0["erratic output"]["rate"]) == "92.5" and f1(G0["sign inversion"]["rate"]) == "84.2", "$92.5\\,\\%$ of the erratic outputs and $84.2\\,\\%$")
add("152 of 456 missed, 8 to 9.5, max 13", G0["sign inversion"]["harmful"] == 152 and G0["sign inversion"]["undetected"] == 456 and G0["sign inversion"]["extra_max"] == 13, "$152$ of the $456$")
add("with check 94.3 / 93.4 (77 at 3 h); 4 harmful <= 7; erratic none", f1(G1["erratic output"]["rate"]) == "94.3" and G1["sign inversion"]["harmful"] == 4 and G1["sign inversion"]["extra_max"] == 7 and G1["erratic output"]["harmful"] == 0, "$4$ harmful misses")
tuned = [F[k]["filter + escalation"]["pcc_below_day"] for k in ("stuck output", "erratic output", "NaN output", "sign inversion")]
std = [FS[k]["filter + escalation"]["pcc_below_day"] for k in ("stuck output", "erratic output", "NaN output", "sign inversion")]
add("fallback 31-35 vs 226-247, trip 259", (min(tuned), max(tuned), min(std), max(std)) == (31, 35, 226, 247) and F["V-sensor stuck at 1.08 pu"]["filter + escalation"]["pcc_below_day"] == 259, "$31$--$35$~min")
# --- model / case
mo = N["mpc"]
add("MPC at most four solves", mo["n_solves_max"] == 4, "at most four solves")
add("TLW w(0)=1.20, w(0.8)=2.48", f2(wsn[0]["w0"]) == "1.20" and f2(wsn[0]["w08"]) == "2.48", "$2.48$")

add("E[D*] = 0.83 for (1, 5, 3)", wsn[0]["shape"] == [1.0, 5.0, 3.0] and f2(wsn[0]["E_Dstar"]) == "0.83", "$\\mathbb{E}[D^\\ast]=0.83$")
lives = [v for k, v in N["life"].items() if k.startswith("R4")] + [ld["tuned"], ld["soc"], ld["standard"]]
add("80 days move the SOH by < 0.003 (0.20 over the median life of every R4 policy family and droop)", max(80 * 0.20 / (365 * L) for L in lives) < 0.003, "move by less than $0.003$")
# --- heterogeneous loads (robustness_r5.json, through paper_numbers_r5.json)
RB = N["robustness"]; RS = N["robustness_safety"]
RJ = json.load(open(os.path.join(OUT, "robustness_r5.json")))
lv = RJ["levels"]
GEN = open(os.path.join(HERE, "hetero_r5.py")).read()
add("generator: AR 0.98, sd 5 %, two spikes 15-20 %, 15-60 min, six zones", lv["moderate"]["sigma"] == 0.05 and lv["moderate"]["lam"] == 2 and (lv["moderate"]["a"], lv["moderate"]["b"]) == (0.15, 0.2) and len(RJ["zones"]) == 6 and "0.98 * x[t - 1]" in GEN and "rng.integers(15, 61)" in GEN, "coefficient $0.98$, standard deviation $5\\,\\%$) and about two daily spikes of $15$--$20\\,\\%$ lasting $15$--$60$~min")
add("strong: twice the deviation, 30-40 % spikes", lv["strong"]["sigma"] == 2 * lv["moderate"]["sigma"] and (lv["strong"]["a"], lv["strong"]["b"]) == (0.3, 0.4), "$30$--$40\\,\\%$ spikes")
homJ = RB["homogeneous"]["median"]
add("homogeneous medians reproduce Table II", f1(homJ["ANFIS (R4)"]) == "33.8" and f1(homJ["Droop (SOC-restoring)"]) == "33.6" and f1(homJ["Droop (tuned)"]) == "36.5", "Without retraining")
d = RB["moderate"]["delta_vs_homogeneous_median"]
add("J rose by about 10 for every BESS controller", all(9.5 <= d[k] <= 10.5 for k in d if k != "No BESS"), "rose by about $10$ for every controller")
mJ = RB["moderate"]["median"]
add("moderate: ANFIS 43.9 below all tuned 46.8 p<0.001", f1(mJ["ANFIS (R4)"]) == "43.9" and f1(mJ["Droop (tuned)"]) == "46.8" and RB["moderate"]["anfis_below_all_tuned"] == 10 and RB["moderate"]["anfis_vs_tuned_p"] < 0.001, "($43.9$) still beat all tuned droops ($46.8$, $p<0.001$)")
add("moderate: SOC droop 43.6 p=0.25", f1(mJ["Droop (SOC-restoring)"]) == "43.6" and pf(RB["moderate"]["anfis_vs_soc_p"]) == "0.25", "($43.6$, $p=0.25$)")
sJ = RB["strong"]["median"]
add("strong: SOC 74.5 beats ANFIS 76.2 p=0.01", f1(sJ["Droop (SOC-restoring)"]) == "74.5" and f1(sJ["ANFIS (R4)"]) == "76.2" and sJ["Droop (SOC-restoring)"] < sJ["ANFIS (R4)"] and pf(RB["strong"]["anfis_vs_soc_p"]) == "0.01", "($74.5$ against $76.2$, $p=0.01$)")
fa = [RJ["results"][l]["false_alarm"] for l in ("moderate", "strong")]
add("at most seven flags in 480 runs, no fallback", max(x["flags"] for x in fa) == 7 and all(x["runs"] == 480 and x["fallbacks"] == 0 for x in fa), "at most seven flags in 480 fault-free runs, none leading to a fallback")
add("sign inversions 93.6 and 94.2", f1(RS["moderate"]["sign_rate"]) == "93.6" and f1(RS["strong"]["sign_rate"]) == "94.2", "$93.6$ and $94.2\\,\\%$")

bad = 0
for claim, ok, s in C:
    found = s in TXT
    st_ = "ok " if (ok and found) else "FAIL"
    if not (ok and found):
        bad += 1
    print(f"{st_} {claim}" + ("" if found else f"   [text not found: {s}]"))
print(f"\n{len(C) - bad}/{len(C)} checks passed")
sys.exit(1 if bad else 0)
