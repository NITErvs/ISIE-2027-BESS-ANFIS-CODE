"""R4 statistics on results/summary_r4.json (written by evaluate_r4.py).
All ten seeds of every ten-seed family exist, so the fixed-sample paired TOST (n = 10) is the primary equivalence test:
no interim looks, hence no alpha spending. Unpaired comparisons (different seed sets) use exact Mann-Whitney and a Welch
TOST. Margins: J, delta = 1 % of the reference median (pre-specified); damage, service life: 5 % of the reference median
(chosen here, after seeing the data, and reported as such). Writes results/summary_r4_stats.json."""
import json, os, sys
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
S = json.load(open(os.path.join(OUT, "summary_r4.json")))
S3 = json.load(open(os.path.join(OUT, "summary_r3.json"))); S3b = json.load(open(os.path.join(OUT, "summary_r3b.json")))
A = 0.05


def col(fam, k):
    return {p["seed"]: p[k] for p in S[fam]["per_seed"]}


def vec(fam, k):
    return np.array([p[k] for p in sorted(S[fam]["per_seed"], key=lambda p: p["seed"])])


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); o = np.argsort(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    return adj.tolist()


def hl(d):
    d = np.asarray(d, float); w = (d[:, None] + d[None, :]) / 2.0
    return float(np.median(w[np.triu_indices(len(d))]))


def paired_tost(x, y, delta):
    d = np.asarray(x) - np.asarray(y); n = len(d); m = d.mean(); se = d.std(ddof=1) / np.sqrt(n)
    pl = 1 - stats.t.cdf((m + delta) / se, n - 1); pu = stats.t.cdf((m - delta) / se, n - 1)
    tc = stats.t.ppf(1 - A, n - 1)
    return dict(n=n, mean_diff=float(m), ci90=[float(m - tc * se), float(m + tc * se)], delta=float(delta),
                p_tost=float(max(pl, pu)), equivalent=bool(max(pl, pu) < A))


def welch_tost(x, y, delta):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = x.mean() - y.mean(); vx = x.var(ddof=1) / len(x); vy = y.var(ddof=1) / len(y); se = np.sqrt(vx + vy)
    df = (vx + vy) ** 2 / (vx ** 2 / (len(x) - 1) + vy ** 2 / (len(y) - 1))
    pl = 1 - stats.t.cdf((m + delta) / se, df); pu = stats.t.cdf((m - delta) / se, df)
    tc = stats.t.ppf(1 - A, df)
    return dict(nx=len(x), ny=len(y), mean_diff=float(m), ci90=[float(m - tc * se), float(m + tc * se)], delta=float(delta),
                p_tost=float(max(pl, pu)), equivalent=bool(max(pl, pu) < A), df=float(df))


R = {}
# ---------------- reference baselines from R3 (unchanged: tuned droop and SOC-restoring droop, five seeds each)
dsoc = S3["droop_soc_seeds"]; dtun = S3["droop_tuned_seeds"]
lsoc = {d["seed"]: d for d in S3b["life_droop_soc_seeds"]}; ltun = {d["seed"]: d for d in S3b["life_droop_seeds"]}
BASE = {"SOC droop": dict(J=[q["J"] for q in dsoc], damage_per_day=[q["damage_per_day"] for q in dsoc],
                          pcc_below_hot=[q["pcc_below_hot"] for q in dsoc], ratio_084_100=[q["ratio_084_100"] for q in dsoc],
                          life_years=[lsoc[q["seed"]]["years"] for q in dsoc]),
        "Tuned droop": dict(J=[q["J"] for q in dtun], damage_per_day=[q["damage_per_day"] for q in dtun],
                            pcc_below_hot=[q["pcc_below_hot"] for q in dtun], ratio_084_100=[q["ratio_084_100"] for q in dtun],
                            life_years=[ltun[q["seed"]]["years"] for q in dtun])}
KEYS = ["J", "J_noE", "damage_per_day", "ratio_084_100", "pcc_below_hot", "lw_below_hot", "chatter_filtered",
        "chatter_unfiltered", "efc_per_day", "loss_cost", "life_years", "life_viol_h_per_year"]
R["summary"] = {fam: {k: dict(median=float(np.median(vec(fam, k))), q1=float(np.percentile(vec(fam, k), 25)),
                              q3=float(np.percentile(vec(fam, k), 75)), min=float(vec(fam, k).min()), max=float(vec(fam, k).max()))
                      for k in KEYS} | dict(n=S[fam]["n"]) for fam in S}
R["baselines"] = {b: {k: dict(median=float(np.median(v)), min=float(min(v)), max=float(max(v))) for k, v in d.items()}
                  for b, d in BASE.items()}

# ---------------- 1) R3 -> R4 for each family (seed-wise pairs: same warm-start swarm, other fitness)
R["r3_to_r4"] = {}
for fam in ("TLW", "Linear", "Linear x1.84", "No SOH", "No f"):
    a, b = f"R3 {fam}", f"R4 {fam}"
    sd = sorted(set(col(a, "J")) & set(col(b, "J")))
    T = {}
    for k in ("J", "damage_per_day", "pcc_below_hot", "chatter_unfiltered", "life_years"):
        x = np.array([col(b, k)[s] for s in sd]); y = np.array([col(a, k)[s] for s in sd])
        T[k] = dict(median_r3=float(np.median(y)), median_r4=float(np.median(x)), hl_diff_r4_minus_r3=hl(x - y),
                    n_r4_lower=int((x < y).sum()), p=float(stats.wilcoxon(x, y).pvalue) if len(sd) >= 5 else None)
    R["r3_to_r4"][fam] = dict(n=len(sd), tests=T)

# ---------------- 2) the three R4 families that share seeds (warm start from the same swarm): TLW vs linear x1.84 vs linear
R["paired_r4"] = {}
for fa, fb in (("R4 TLW", "R4 Linear x1.84"), ("R4 TLW", "R4 Linear"), ("R4 Linear x1.84", "R4 Linear")):
    sd = sorted(set(col(fa, "J")) & set(col(fb, "J")))
    T = {}
    for k in ("J", "J_noE", "damage_per_day", "ratio_084_100", "pcc_below_hot", "life_years", "life_viol_h_per_year", "chatter_filtered"):
        x = np.array([col(fa, k)[s] for s in sd]); y = np.array([col(fb, k)[s] for s in sd])
        T[k] = dict(median_a=float(np.median(x)), median_b=float(np.median(y)), hl_diff=hl(x - y), n_a_lower=int((x < y).sum()),
                    p_wilcoxon=float(stats.wilcoxon(x, y).pvalue))
    ps = [T[k]["p_wilcoxon"] for k in ("J", "damage_per_day", "ratio_084_100", "life_years")]
    for k, ph in zip(("J", "damage_per_day", "ratio_084_100", "life_years"), holm(ps)):
        T[k]["p_holm4"] = ph
    ref_J = float(np.median([col(fb, "J")[s] for s in sd]))
    T["J"]["tost"] = paired_tost([col(fa, "J")[s] for s in sd], [col(fb, "J")[s] for s in sd], 0.01 * ref_J)
    for k in ("damage_per_day", "life_years"):
        ref = float(np.median([col(fb, k)[s] for s in sd]))
        T[k]["tost5pct"] = paired_tost([col(fa, k)[s] for s in sd], [col(fb, k)[s] for s in sd], 0.05 * ref)
    R["paired_r4"][f"{fa} vs {fb}"] = dict(seeds=sd, tests=T)

# ---------------- 3) R4 ANFIS (TLW) and the linear x1.84 policy against the SOC-restoring droop (unpaired, 10 vs 5 seeds)
R["vs_droop"] = {}
for fam in ("R4 TLW", "R4 Linear x1.84", "R4 Linear"):
    for b in ("SOC droop", "Tuned droop"):
        T = {}
        for k in ("J", "damage_per_day", "pcc_below_hot", "life_years"):
            x = vec(fam, k); y = np.array(BASE[b][k])
            ref = float(np.median(y)); dl = (0.01 if k == "J" else 0.05) * ref
            T[k] = dict(median_anfis=float(np.median(x)), median_droop=float(np.median(y)),
                        n_below_all=int((x < y.min()).sum()), p_mw=float(stats.mannwhitneyu(x, y, method="exact").pvalue),
                        tost=welch_tost(x, y, dl), margin_rule="1 % of droop median (J, pre-specified)" if k == "J" else "5 % of droop median (post hoc)")
        R["vs_droop"][f"{fam} vs {b}"] = T

# ---------------- 4) input ablations under R4 (TLW ten seeds against five seeds without the input; start swarms differ)
R["abl_r4"] = {}
for lab, fam in (("No SOH input", "R4 No SOH"), ("No f input", "R4 No f")):
    T = {}
    ks = ("J", "damage_per_day", "ratio_084_100", "life_years")
    for k in ks + ("pcc_below_hot",):
        a = vec("R4 TLW", k); b = vec(fam, k)
        T[k] = dict(median_with=float(np.median(a)), median_without=float(np.median(b)), n_without_below_all=int((b < a.min()).sum()),
                    n_without_above_all=int((b > a.max()).sum()), p=float(stats.mannwhitneyu(a, b, method="exact").pvalue))
    for k, ph in zip(ks, holm([T[k]["p"] for k in ks])):
        T[k]["p_holm4"] = ph
    R["abl_r4"][lab] = T

# ---------------- 5) chatter: does the filter-in-loop policy still need the filter? (unfiltered vs filtered, R3 vs R4)
R["chatter"] = {fam: dict(unfiltered=float(np.median(vec(fam, "chatter_unfiltered"))), filtered=float(np.median(vec(fam, "chatter_filtered"))))
                for fam in ("R3 TLW", "R4 TLW", "R3 Linear x1.84", "R4 Linear x1.84")}
json.dump(R, open(os.path.join(OUT, "summary_r4_stats.json"), "w"), indent=1, default=float)

if __name__ == "__main__" and "--quiet" not in sys.argv:
    print("=== medians (IQR) per family")
    for fam in S:
        s = R["summary"][fam]
        print(f"{fam:17s} n={s['n']:2d} J {s['J']['median']:6.2f} dmg {s['damage_per_day']['median']*1e4:5.2f}e-4 ratio {s['ratio_084_100']['median']:5.2f} "
              f"PCC<.95 hot {s['pcc_below_hot']['median']:5.2f} life {s['life_years']['median']:5.2f} y chat f/u {s['chatter_filtered']['median']:.5f}/{s['chatter_unfiltered']['median']:.5f}")
    print("baselines", {b: {k: round(v["median"], 4 if k != "damage_per_day" else 6) for k, v in d.items()} for b, d in R["baselines"].items()})
    print("=== R3 -> R4"); print(json.dumps({f: {k: (round(v['median_r3'], 4), round(v['median_r4'], 4), v['p']) for k, v in d['tests'].items()} for f, d in R["r3_to_r4"].items()}, indent=0, default=float))
