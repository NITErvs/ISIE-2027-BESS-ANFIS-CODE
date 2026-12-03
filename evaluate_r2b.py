"""R2 evaluation, part 2: ablations and paired tests, three-fold budget, escalation
calibration and false alarms, fault injection, service life, and the sensitivity of the
remaining-value weight to the TLW shape (decision D22). Writes results/summary_r2b.json."""
import json, os
import numpy as np
from scipy import stats
import model2 as m2
from model2 import P
import sim3
import fastsim2 as fs
from evaluate_r2 import (load_runs, median_run, metrics, eval_anfis, summarise, holm, TE, OUT, SPEC, S_FIG)

S = {}
alg_file = os.path.join(OUT, "ablation_alg.json")
ALG = json.load(open(alg_file))["alg"] if os.path.exists(alg_file) else "PSO"
S["ablation_alg"] = ALG
TAG_ALG = ("warm", "PSO") if ALG == "PSO-warm" else ("main", ALG)   # where the proposed policies live

# ---------------- 1) ablations (TLW and linear: 10 seeds; input ablations: 5 seeds) and TLW vs linear paired
S["abl"] = {}
# TLW and linear cost: all ten seeds; input ablations: their five seeds (Delos I5)
for lab, tag in (("TLW (proposed)", "main"), ("Linear cost", "lin"), ("No SOH input", "nosoh"), ("No f input", "nof")):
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
pairs = sorted(set(tl) & set(ln))
if len(pairs) >= 5:
    A = {s: metrics(eval_anfis(tl[s]["sel"])) for s in pairs}
    B = {s: metrics(eval_anfis(ln[s]["sel"])) for s in pairs}
    keys = ["damage_per_day", "ratio_084_100", "pcc_below_hot", "J", "lw_below_hot", "loss_cost", "efc_per_day"]
    planned = ["damage_per_day", "ratio_084_100", "pcc_below_hot", "J"]
    T = {}
    for k in keys:
        x = np.array([A[s][k] for s in pairs]); y = np.array([B[s][k] for s in pairs])
        T[k] = dict(tlw=x.tolist(), lin=y.tolist(), median_tlw=float(np.median(x)), median_lin=float(np.median(y)),
                    median_diff=float(np.median(x - y)), n_tlw_lower=int((x < y).sum()),
                    p=float(stats.wilcoxon(x, y).pvalue))
    for k, pa in zip(planned, holm([T[k]["p"] for k in planned])):
        T[k]["p_holm"] = pa
    S["paired_tlw_lin"] = dict(seeds=pairs, planned=planned, tests=T)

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
for tg, a in (("main", "MPA"), ("main", "PSO"), ("warm", "PSO"), ("lin", "rule")):
    v = []
    for r in load_runs(tg, a):
        o = sim3.evaluate("anfis", tr, SPEC, np.atleast_2d(r["sel"]))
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
    s1_ = json.load(open(os.path.join(OUT, "summary_r2.json")))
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
            o = sim3.evaluate("anfis", sc, SPEC, np.atleast_2d(theta), mask=mask)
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
dfile = os.path.join(OUT, "summary_r2.json")
if os.path.exists(dfile):
    s1 = json.load(open(dfile))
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
S["life_seeds"] = {}
for lab, runs in (("TLW", [tl[s] for s in sorted(tl)]), ("Linear", [ln[s] for s in sorted(ln)])):
    S["life_seeds"][lab] = [dict(seed=r["seed"], **life("anfis", theta=r["sel"],
                                                        key=f"{lab}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}"))
                            for r in runs]
for lab, tag in (("No SOH input", "nosoh"), ("No f input", "nof")):
    runs = load_runs(tag, "rule")
    if runs:
        S["life_seeds"][lab] = [dict(seed=r["seed"], **life("anfis", theta=r["sel"], mask=r["mask"],
                                                            key=f"{tag}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}"))
                                for r in runs]
S["life_abl_tests"] = {}
for lab in ("No SOH input", "No f input"):
    if lab in S["life_seeds"]:
        T_ = {}
        for k in ("years", "viol_h_per_year", "loss_usd_per_year"):
            a = [d[k] for d in S["life_seeds"]["TLW"]]; b = [d[k] for d in S["life_seeds"][lab]]
            T_[k] = dict(median_with=float(np.median(a)), median_without=float(np.median(b)),
                         p=float(stats.mannwhitneyu(a, b, method="exact").pvalue))
        S["life_abl_tests"][lab] = T_
if pairs:
    lt = {d["seed"]: d for d in S["life_seeds"]["TLW"]}; ll = {d["seed"]: d for d in S["life_seeds"]["Linear"]}
    pp = [s for s in pairs if s in lt and s in ll]
    if len(pp) >= 5:
        S["life_paired"] = {}
        for k in ("years", "viol_h_per_year", "loss_usd_per_year"):
            x = np.array([lt[s][k] for s in pp]); y = np.array([ll[s][k] for s in pp])
            S["life_paired"][k] = dict(median_tlw=float(np.median(x)), median_lin=float(np.median(y)),
                                       n_tlw_higher=int((x > y).sum()), p=float(stats.wilcoxon(x, y).pvalue))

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

json.dump(S, open(os.path.join(OUT, "summary_r2b.json"), "w"), indent=1, default=float)
print(json.dumps({k: S[k] for k in S if k in ("ablation_alg", "escalation", "false_alarm", "long", "life_paired")},
                 indent=1, default=float)[:3000])
