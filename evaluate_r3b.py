"""R3 evaluation, part 2: ablations and paired tests (TLW, linear and scale-matched linear cost),
three-fold budget, escalation calibration and false alarms, fault injection (one window and the
extended grid of 10 policies x 48 days x 6 onsets), service life, and the sensitivity of the
remaining-value weight to the TLW shape (D22). All ANFIS policies are evaluated with the output
filter (D34) and the escalation judges the requested set-point with no margin (D35).
Writes results/summary_r3b.json."""
import json, os
import numpy as np
from scipy import stats
import model2 as m2
from model2 import P
import sim3
import fastsim2 as fs
from evaluate_r3 import (load_runs, median_run, metrics, eval_anfis, esc_eval, summarise, holm, TE, OUT, SPEC, S_FIG,
                         ALPHA_OUT)

S = {}
alg_file = os.path.join(OUT, "ablation_alg.json")
ALG = json.load(open(alg_file))["alg"] if os.path.exists(alg_file) else "PSO"
S["ablation_alg"] = ALG
TAG_ALG = ("warm", "PSO") if ALG == "PSO-warm" else ("main", ALG)   # where the proposed policies live

# ---------------- 1) ablations (TLW and linear: 10 seeds; input ablations: 5 seeds) and TLW vs linear paired
S["abl"] = {}
# TLW and linear cost: all ten seeds; input ablations: their five seeds (Delos I5)
for lab, tag in (("TLW (proposed)", "main"), ("Linear cost", "lin"), ("Linear cost x1.84", "linc"),
                 ("No SOH input", "nosoh"), ("No f input", "nof")):
    runs = load_runs(*TAG_ALG) if tag == "main" else load_runs(tag, "rule")
    if runs:
        S["abl"][lab] = summarise(runs)
# input ablations against the proposed policy: exact Mann-Whitney (the ablations start from another
# least-squares seed, so seeds are not paired)
S["abl_tests"] = {}
for lab in ("No SOH input", "No f input"):
    if lab in S["abl"] and "TLW (proposed)" in S["abl"]:
        T_ = {}
        for k in ("J", "damage_per_day", "ratio_084_100", "pcc_below_hot", "lw_below_hot"):
            a = [p[k] for p in S["abl"]["TLW (proposed)"]["per_seed"]]
            b = [p[k] for p in S["abl"][lab]["per_seed"]]
            T_[k] = dict(median_with=float(np.median(a)), median_without=float(np.median(b)), n_without=len(b),
                         n_without_below_all=int(sum(x < min(a) for x in b)),
                         p=float(stats.mannwhitneyu(a, b, method="exact").pvalue))
        S["abl_tests"][lab] = T_

tl = {r["seed"]: r for r in load_runs(*TAG_ALG)}
ln = {r["seed"]: r for r in load_runs("lin", "rule")}
lc = {r["seed"]: r for r in load_runs("linc", "rule")}
MT = {}                       # test metrics per family and seed (computed once)
for fam_, runs_ in (("tlw", tl), ("lin", ln), ("linc", lc)):
    MT[fam_] = {s_: metrics(eval_anfis(r_["sel"])) for s_, r_ in runs_.items()}
keys = ["damage_per_day", "ratio_084_100", "pcc_below_hot", "J", "lw_below_hot", "loss_cost", "efc_per_day"]
planned = ["damage_per_day", "ratio_084_100", "pcc_below_hot", "J"]


def paired(fa, fb):
    """Wilcoxon signed-rank tests over the seeds two families share (same initial swarm), with Holm
    correction over the four planned comparisons."""
    pr = sorted(set(MT[fa]) & set(MT[fb]))
    if len(pr) < 5:
        return None
    T = {}
    for k in keys:
        x = np.array([MT[fa][s_][k] for s_ in pr]); y = np.array([MT[fb][s_][k] for s_ in pr])
        T[k] = dict(a=x.tolist(), b=y.tolist(), median_a=float(np.median(x)), median_b=float(np.median(y)),
                    median_diff=float(np.median(x - y)), n_a_lower=int((x < y).sum()),
                    p=float(stats.wilcoxon(x, y).pvalue))
    for k, pa in zip(planned, holm([T[k]["p"] for k in planned])):
        T[k]["p_holm"] = pa
    return dict(seeds=pr, planned=planned, tests=T)


S["paired"] = {}
for fa, fb in (("tlw", "lin"), ("tlw", "linc"), ("linc", "lin")):
    r_ = paired(fa, fb)
    if r_:
        S["paired"][f"{fa}_vs_{fb}"] = r_
pairs = S["paired"].get("tlw_vs_lin", {}).get("seeds", [])

# ---------------- 2) three-fold budget (seeds 1-3)
S["long"] = {}
for a in ("MPA", "PSO"):
    lr = load_runs("long", a); mr = {r["seed"]: r for r in load_runs("main", a)}
    per = []
    for r in lr:
        if r["seed"] not in mr:
            continue
        t18 = metrics(eval_anfis(r["sel"]))["J"]; t6 = metrics(eval_anfis(mr[r["seed"]]["sel"]))["J"]
        per.append(dict(seed=r["seed"], train_6k=mr[r["seed"]]["fbest"], train_18k=r["fbest"],
                        val_6k=mr[r["seed"]]["fsel"], val_18k=r["fsel"], test_6k=t6, test_18k=t18))
    if per:
        S["long"][a] = dict(per_seed=per, median={k: float(np.median([p[k] for p in per])) for k in per[0] if k != "seed"})

# ---------------- 3) escalation threshold (training days, all main policies) and false alarms
# epsilon = twice the largest excess of the raw request over the capability circle on the training
# days, over the policies of the deployed family (TAG_ALG); the other families are reported only.
tr = m2.train_set()
fam = {}
for tg, a in (("main", "MPA"), ("main", "PSO"), ("warm", "PSO"), ("lin", "rule"), ("linc", "rule")):
    v = []
    for r in load_runs(tg, a):
        o = eval_anfis(r["sel"], sc=tr)                 # deployed form: with the output filter
        v.append(float(o["res"][0, :, fs.R_MAXDIST].max()))
    if v:
        fam[f"{tg}_{a}"] = dict(max=max(v), median=float(np.median(v)))
mx = fam[f"{TAG_ALG[0]}_{TAG_ALG[1]}"]["max"]
eps = round(max(2.0 * mx, 0.10), 2)
ESC = dict(sim3.ESC, eps=eps)
S["escalation"] = dict(max_training_excess=mx, eps=eps, win=ESC["win"], n1=ESC["n1"], dvs=ESC["dvs"],
                       family="%s_%s" % TAG_ALG, by_family=fam)
main_alg = load_runs(*TAG_ALG)
if main_alg:
    rep = median_run(main_alg)
    S["representative"] = dict(alg=ALG, seed=rep["seed"])
    fa = dict(fallbacks=0, trips=0, flags=0.0, scenarios=0, policies=0)
    for r in main_alg:
        o = eval_anfis(r["sel"], esc_on=True, esc=ESC)
        rr = o["res"][0]
        fa["fallbacks"] += int((rr[:, fs.R_TFB] >= 0).sum()); fa["trips"] += int((rr[:, fs.R_TTRIP] >= 0).sum())
        fa["flags"] += float(rr[:, fs.R_NFLAG].sum()); fa["scenarios"] += rr.shape[0]; fa["policies"] += 1
    S["false_alarm"] = fa
    # ---------------- 4) fault injection on the representative policy
    names = {1: "stuck output", 2: "erratic output", 3: "NaN output", 4: "sign inversion", 5: "V-sensor stuck at 1.08 pu"}
    cfgs = {"no safety layer": dict(use_filter=False, esc_on=False), "filter only": dict(use_filter=True, esc_on=False),
            "filter + escalation": dict(use_filter=True, esc_on=True)}
    t0, ln_ = 720, 30
    win = slice(720, 780)
    sc1 = {k: (v[S_FIG:S_FIG + 1] if isinstance(v, np.ndarray) else v) for k, v in TE.items()}
    # fallback law (D31): the tuned droop; the standard droop is kept as a secondary record
    s1_ = json.load(open(os.path.join(OUT, "summary_r3.json")))
    DPF = {"tuned": np.array(s1_["baselines"]["Droop (tuned)"]["params"]), "standard": fs.DP_STD}
    S["fallback"] = "tuned droop"
    for fbk, key in (("tuned", "faults"), ("standard", "faults_std_fallback")):
      S[key] = {}
      for ft in [0, 1, 2, 3, 4, 5]:
        S[key][names.get(ft, "none")] = {}
        for cn, cf in cfgs.items():
            o = eval_anfis(rep["sel"], sc=sc1, rec=True, fault=(ft, t0, ln_), esc=ESC, dpf=DPF[fbk], **cf)
            rr = o["res"][0, 0]
            S[key][names.get(ft, "none")][cn] = dict(
                vmin_window=float(o["V"][0, 0, win].min()), vmin_day=float(rr[fs.R_VMINPCC]),
                pcc_below_day=float(rr[fs.R_MBPCC]), soc_min=float(rr[fs.R_SOCMIN]), soc_out_min=float(rr[fs.R_NSOC]),
                ramp_viol=float(rr[fs.R_NRAMP]),
                t_fallback=float(rr[fs.R_TFB] - t0) if rr[fs.R_TFB] >= 0 else None,
                t_trip=float(rr[fs.R_TTRIP] - t0) if rr[fs.R_TTRIP] >= 0 else None)

    # ---------------- 4b) extended fault grid (R3): all deployed policies, all 48 test scenarios, six onsets
    ONSETS = [180, 540, 720, 900, 1080, 1260]          # 03, 09, 12, 15, 18 and 21 h; 30-min faults
    TH = np.vstack([r["sel"] for r in main_alg])
    o_nf = eval_anfis(TH, rec=True, use_filter=True, esc_on=True, esc=ESC, dpf=DPF["tuned"])
    G = {}
    for ft in [1, 2, 3, 4, 5]:
        per = []
        for t0g in ONSETS:
            o = eval_anfis(TH, rec=True, use_filter=True, esc_on=True, esc=ESC, dpf=DPF["tuned"], fault=(ft, t0g, 30))
            r_ = o["res"]; tfb = r_[:, :, fs.R_TFB]; ttr = r_[:, :, fs.R_TTRIP]
            det = np.where(tfb >= 0, tfb, np.where(ttr >= 0, ttr, np.nan)) - t0g
            und = np.isnan(det)
            wg = slice(t0g, min(t0g + 60, 1440))
            extra = (o["V"][:, :, wg] < P["Vmin"]).sum(-1) - (o_nf["V"][:, :, wg] < P["Vmin"]).sum(-1)
            per.append(dict(onset_h=t0g // 60, n=int(det.size), detected=int((~und).sum()),
                            early=int(((tfb >= 0) & (tfb < t0g)).sum()),
                            delay_min=float(np.nanmin(det)) if (~und).any() else None,
                            delay_median=float(np.nanmedian(det)) if (~und).any() else None,
                            delay_max=float(np.nanmax(det)) if (~und).any() else None,
                            trips=int((ttr >= 0).sum()),
                            undetected_harmful=int((und & (extra > 0)).sum()),
                            undetected_extra_min_median=float(np.median(extra[und & (extra > 0)])) if (und & (extra > 0)).any() else 0.0,
                            undetected_extra_min_max=int(extra[und].max()) if und.any() else 0))
        tot = sum(p_["n"] for p_ in per); dt_ = sum(p_["detected"] for p_ in per)
        dl = [p_ for p_ in per if p_["delay_min"] is not None]
        G[names[ft]] = dict(by_onset=per, n=tot, detected=dt_, rate=dt_ / tot,
                            delay_min=min(p_["delay_min"] for p_ in dl) if dl else None,
                            delay_max=max(p_["delay_max"] for p_ in dl) if dl else None,
                            trips=sum(p_["trips"] for p_ in per),
                            undetected_harmful=sum(p_["undetected_harmful"] for p_ in per))
    S["fault_grid"] = dict(onsets_h=[t // 60 for t in ONSETS], duration_min=30, policies=len(main_alg),
                           scenarios=int(TE["mult"].shape[0]), false_fallbacks_nofault=int((o_nf["res"][:, :, fs.R_TFB] >= 0).sum()),
                           faults=G)

# ---------------- 5) service life (SOH feedback, random days), all seeds of TLW and linear cost
LIFE_CACHE = os.path.join(OUT, "life_cache.json")
_LC = json.load(open(LIFE_CACHE)) if os.path.exists(LIFE_CACHE) else {}


def life(ctrl, theta=None, dp=None, mask=None, years=80, seed=777, chunk=30, key=None):
    """Service life with SOH feedback; results cached by key (label, seed and a fingerprint of the
    parameters). The day pool (seed 777), horizon and chunk are fixed: clear results/life_cache.json if
    they or the simulator change."""
    if key is not None and key in _LC:
        return dict(_LC[key])
    out = _life(ctrl, theta, dp, mask, years, seed, chunk)
    if key is not None:
        _LC[key] = out
        json.dump(_LC, open(LIFE_CACHE, "w"), indent=1)
    return out


def _life(ctrl, theta=None, dp=None, mask=None, years=80, seed=777, chunk=30):
    rng = np.random.default_rng(seed)
    pool = m2.make_set(seed, 36, 24, soh_levels=[1.0])
    soh, day, viol, lw, closs = 1.0, 0, 0.0, 0.0, 0.0
    while soh > P["SOH_EOL"] and day < years * 365:
        idx = rng.integers(0, pool["mult"].shape[0], chunk)
        sc = {k: pool[k][idx] for k in ("mult", "Tamb", "f", "hot")}
        sc["SOH"] = np.full(chunk, soh)
        if ctrl == "anfis":
            o = eval_anfis(theta, mask=mask, sc=sc)       # with the output filter (D34)
        else:
            o = sim3.evaluate(ctrl, sc, dp=dp)
        r = o["res"][0]
        soh -= (1.0 - P["SOH_EOL"]) * r[:, fs.R_DELTA].sum()
        viol += r[:, fs.R_MBPCC].sum(); lw += r[:, fs.R_MBLW].sum(); closs += o["closs"][0].sum()
        day += chunk
    yrs = day / 365.0
    return dict(years=yrs if soh <= P["SOH_EOL"] else float(years), censored=bool(soh > P["SOH_EOL"]),
                viol_h_per_year=viol / 60.0 / yrs, lw_h_per_year=lw / 60.0 / yrs, loss_usd_per_year=closs / yrs)

S["life"] = {"Droop (standard)": life("droop", key="droop_std")}
dfile = os.path.join(OUT, "summary_r3.json")
s1 = json.load(open(dfile)) if os.path.exists(dfile) else {}
if s1:
    if "Droop (tuned)" in s1.get("baselines", {}):
        dpt = np.array(s1["baselines"]["Droop (tuned)"]["params"])
        S["life"]["Droop (tuned)"] = life("droop", dp=dpt, key="droop_tuned_" + "_".join(f"{v:.6g}" for v in dpt))
    if "droop_tuned_seeds" in s1:
        lst = []
        for q in s1["droop_tuned_seeds"]:
            dpq = np.array(q["params"])
            lst.append(dict(seed=q["seed"], **life("droop", dp=dpq, key="droop_tuned_" + "_".join(f"{v:.6g}" for v in dpq))))
        S["life_droop_seeds"] = lst
        S["life"]["Droop (tuned, median)"] = {k: float(np.median([d[k] for d in lst]))
                                              for k in ("years", "viol_h_per_year", "lw_h_per_year", "loss_usd_per_year")}
LP = f"_lp{ALPHA_OUT:g}"                          # cache keys of the filtered policies (R3)
S["life_seeds"] = {}
for lab, runs in (("TLW", [tl[s] for s in sorted(tl)]), ("Linear", [ln[s] for s in sorted(ln)]),
                  ("Linear x1.84", [lc[s] for s in sorted(lc)])):
    if runs:
        S["life_seeds"][lab] = [dict(seed=r["seed"], **life("anfis", theta=r["sel"],
                                                            key=f"{lab}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}"))
                                for r in runs]
for lab, tag in (("No SOH input", "nosoh"), ("No f input", "nof")):
    runs = load_runs(tag, "rule")
    if runs:
        S["life_seeds"][lab] = [dict(seed=r["seed"], **life("anfis", theta=r["sel"], mask=r["mask"],
                                                            key=f"{tag}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}"))
                                for r in runs]
if "droop_soc_seeds" in s1:
    lst = []
    for q in s1["droop_soc_seeds"]:
        dpq = np.array(q["params"])
        lst.append(dict(seed=q["seed"], **life("droop", dp=dpq, key="droop_soc_" + "_".join(f"{v:.6g}" for v in dpq))))
    S["life_droop_soc_seeds"] = lst
    S["life"]["Droop (SOC-restoring, median)"] = {k: float(np.median([d[k] for d in lst]))
                                                  for k in ("years", "viol_h_per_year", "lw_h_per_year", "loss_usd_per_year")}
S["life_abl_tests"] = {}
for lab in ("No SOH input", "No f input"):
    if lab in S["life_seeds"]:
        T_ = {}
        for k in ("years", "viol_h_per_year", "loss_usd_per_year"):
            a = [d[k] for d in S["life_seeds"]["TLW"]]; b = [d[k] for d in S["life_seeds"][lab]]
            T_[k] = dict(median_with=float(np.median(a)), median_without=float(np.median(b)),
                         p=float(stats.mannwhitneyu(a, b, method="exact").pvalue))
        S["life_abl_tests"][lab] = T_
S["life_paired"] = {}
for la, lb in (("TLW", "Linear"), ("TLW", "Linear x1.84"), ("Linear x1.84", "Linear")):
    if la in S["life_seeds"] and lb in S["life_seeds"]:
        da = {d["seed"]: d for d in S["life_seeds"][la]}; db = {d["seed"]: d for d in S["life_seeds"][lb]}
        pp = sorted(set(da) & set(db))
        if len(pp) >= 5:
            R_ = {}
            for k in ("years", "viol_h_per_year", "loss_usd_per_year"):
                x = np.array([da[s_][k] for s_ in pp]); y = np.array([db[s_][k] for s_ in pp])
                R_[k] = dict(median_a=float(np.median(x)), median_b=float(np.median(y)),
                             n_a_higher=int((x > y).sum()), p=float(stats.wilcoxon(x, y).pvalue))
            S["life_paired"][f"{la} vs {lb}"] = R_
# Holm over the four reported input-ablation comparisons (J, damage, ratio, service life)
for lab in ("No SOH input", "No f input"):
    if lab in S.get("abl_tests", {}) and lab in S["life_abl_tests"]:
        ks = [("J", S["abl_tests"][lab]["J"]), ("damage_per_day", S["abl_tests"][lab]["damage_per_day"]),
              ("ratio_084_100", S["abl_tests"][lab]["ratio_084_100"]), ("years", S["life_abl_tests"][lab]["years"])]
        for (k, d), ph in zip(ks, holm([d["p"] for _, d in ks])):
            d["p_holm4"] = ph

# ---------------- 6) sensitivity of the remaining-value weight to the TLW shape (D22)
shapes = [(1.0, 5.0, 3.0), (1.0, 2.0, 1.0), (1.0, 3.0, 2.0), (1.0, 8.0, 5.0), (0.7, 5.0, 3.0)]
S["w_sensitivity"] = []
xs = np.linspace(0, 1, 20001)
for lam, k, al in shapes:
    _, _, Sv = m2.tlw_pdf_cdf(xs, lam, k, al, survival=True)
    ED = float(np.trapezoid(Sv, xs))
    w = m2.mrl_weight(np.array([0.0, 0.4, 0.8, 0.999]), lam, k, al)
    wg = m2.mrl_weight(xs, lam, k, al)
    S["w_sensitivity"].append(dict(shape=[lam, k, al], E_Dstar=ED, w0=float(w[0]), w04=float(w[1]),
                                   w08=float(w[2]), w_end=float(w[3]), w_max=float(wg.max()),
                                   x_wmax=float(xs[int(np.argmax(wg))])))

json.dump(S, open(os.path.join(OUT, "summary_r3b.json"), "w"), indent=1, default=float)
print(json.dumps({k: S[k] for k in S if k in ("ablation_alg", "escalation", "false_alarm", "long", "life_paired")},
                 indent=1, default=float)[:3000])
