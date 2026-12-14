"""R7 (FolioReview Rev6, R3-W1 critical, Q1/Q3/Q5): is the droop parity an artifact of the 6 000-evaluation budget?
Families (all with the output filter in the loop and the TLW cost):
  ANFIS 6k        warmf        R4, 10 seeds (the policy of the paper)
  ANFIS 40k       warmf40k     R7, 10 seeds; its first 6 000 evaluations are identical to warmf (same swarm, same RNG)
  ANFIS 40k, 90   warmf40kp90  R7, 5 seeds, 90 particles
  ANFIS 40k cold  coldf40k     R7, 5 seeds, random initial swarm (no imitation start)
  ANFIS v10/v40   warmfv10/40  R7, 5 seeds, 6 000 evaluations, velocity limit 10 % / 40 % of the range
  SOC droop 6k    droopsoc     R3 + R6, 10 seeds
  SOC droop 40k   droopsoc40k  R7, 10 seeds
Test metrics on the 48 test scenarios, service life with SOH feedback (same day pool and cache), heterogeneous loads
(R5 generator, moderate and strong) for the 40k families. Writes results/summary_r7_budget.json."""
import glob, json, os
import numpy as np
from scipy import stats
import sim3
from evaluate_r3 import load_runs, metrics, eval_anfis, TE, OUT
from evaluate_r4 import life as life_anfis, LP
from evaluate_r3b import life as life_generic
from hetero_r5 import LEVELS, hetero

R = {"families": {}}


def droop_runs(tag):
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, f"{tag}_s*.npz"))):
        s = int(f.rsplit("_s", 1)[1].split(".")[0]); d = np.load(f)
        out.append(dict(seed=s, sel=d["sel"], fsel=float(d["fsel"]), fbest=float(d["fbest"]), hist=d["hist"], val_hist=d["val_hist"]))
    return sorted(out, key=lambda r: r["seed"])


def summarize(lab, per):
    med = {k: float(np.median([p[k] for p in per])) for k in per[0] if k not in ("seed",) and isinstance(per[0][k], (int, float))}
    R["families"][lab] = dict(n=len(per), median=med, per_seed=per)
    print(f"{lab:16s} n {len(per):2d}  J {med['J']:6.2f}  damage {med['damage_per_day']*1e4:5.2f}e-4  life {med.get('life_years', float('nan')):5.2f}  "
          f"train {med['f_train']:6.2f}  val {med['f_val']:6.2f}", flush=True)


ANF = [("ANFIS 6k", "warmf", True), ("ANFIS 40k", "warmf40k", True), ("ANFIS 40k, 90 particles", "warmf40kp90", True),
       ("ANFIS 40k, cold start", "coldf40k", True), ("ANFIS 6k, v 10 %", "warmfv10", False), ("ANFIS 6k, v 40 %", "warmfv40", False)]
runs_by = {}
for lab, tag, with_life in ANF:
    runs = sorted(load_runs(tag, "PSO"), key=lambda r: r["seed"]); runs_by[lab] = runs
    per = []
    for r in runs:
        m = metrics(eval_anfis(r["sel"], r["mask"]))
        d = np.load(os.path.join(OUT, f"{tag}_PSO_s{r['seed']}.npz"))
        p = dict(seed=r["seed"], J=m["J"], damage_per_day=m["damage_per_day"], pcc_below_hot=m["pcc_below_hot"],
                 f_train=float(d["fbest"]), f_val=float(d["fsel"]), sel_eval=int(np.asarray(d["val_hist"])[np.argmin(np.asarray(d["val_hist"])[:, 1]), 0]))
        if with_life:
            lf = life_anfis(f"R4_{tag}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}", r["sel"], r["mask"])
            p["life_years"] = lf["years"]
        per.append(p)
    summarize(lab, per)

dr_by = {}
for lab, tag in (("SOC droop 6k", "droopsoc"), ("SOC droop 40k", "droopsoc40k")):
    runs = droop_runs(tag); dr_by[lab] = runs
    per = []
    for r in runs:
        m = metrics(sim3.evaluate("droop", TE, dp=r["sel"]))
        lf = life_generic("droop", dp=r["sel"], key=("droop_soc_" if tag == "droopsoc" else f"{tag}_") + "_".join(f"{v:.6g}" for v in r["sel"]))
        per.append(dict(seed=r["seed"], J=m["J"], damage_per_day=m["damage_per_day"], pcc_below_hot=m["pcc_below_hot"],
                        f_train=r["fbest"], f_val=r["fsel"], life_years=lf["years"],
                        sel_eval=int(np.asarray(r["val_hist"])[np.argmin(np.asarray(r["val_hist"])[:, 1]), 0])))
    summarize(lab, per)

F = R["families"]
J = lambda lab: np.array([p["J"] for p in F[lab]["per_seed"]])
col = lambda lab, k: np.array([p[k] for p in F[lab]["per_seed"]])


def mw(a, b):
    return float(stats.mannwhitneyu(a, b, method="exact").pvalue)


def wx(a, b):
    return float(stats.wilcoxon(a, b).pvalue)


def tost(a, b, margin):
    """Welch TOST of mean(a) - mean(b) within +-margin; 90 % CI."""
    d = a.mean() - b.mean(); va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size; se = np.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (a.size - 1) + vb ** 2 / (b.size - 1))
    p = max(stats.t.sf((d + margin) / se, df), stats.t.cdf((d - margin) / se, df))
    h = stats.t.ppf(0.95, df) * se
    return dict(diff=float(d), ci90=[float(d - h), float(d + h)], p=float(p), equivalent=bool(p < 0.05), margin=float(margin))


C = {}
a6, a40, d6, d40 = J("ANFIS 6k"), J("ANFIS 40k"), J("SOC droop 6k"), J("SOC droop 40k")
C["ANFIS 40k vs ANFIS 6k (paired)"] = dict(diff_median=float(np.median(a40 - a6)), n_lower=int((a40 < a6).sum()), p=wx(a40, a6),
                                           life_diff_median=float(np.median(col("ANFIS 40k", "life_years") - col("ANFIS 6k", "life_years"))),
                                           p_life=wx(col("ANFIS 40k", "life_years"), col("ANFIS 6k", "life_years")))
C["SOC droop 40k vs 6k (paired)"] = dict(diff_median=float(np.median(d40 - d6)), n_lower=int((d40 < d6).sum()), p=wx(d40, d6))
margin = 0.01 * float(np.median(d6))
for an, dn in (("ANFIS 40k", "SOC droop 6k"), ("ANFIS 40k", "SOC droop 40k"), ("ANFIS 6k", "SOC droop 6k")):
    a, b = J(an), J(dn)
    C[f"{an} vs {dn}"] = dict(median_a=float(np.median(a)), median_b=float(np.median(b)), p=mw(a, b),
                              n_a_below_all_b=int((a < b.min()).sum()), tost=tost(a, b, margin),
                              p_life=mw(col(an, "life_years"), col(dn, "life_years")),
                              life_a=float(np.median(col(an, "life_years"))), life_b=float(np.median(col(dn, "life_years"))))
for v in ("ANFIS 40k, 90 particles", "ANFIS 40k, cold start"):
    C[f"{v} vs ANFIS 40k"] = dict(median_a=float(np.median(J(v))), median_b=float(np.median(a40)), p=mw(J(v), a40))
    C[f"{v} vs SOC droop 40k"] = dict(median_a=float(np.median(J(v))), median_b=float(np.median(d40)), p=mw(J(v), d40))
for v in ("ANFIS 6k, v 10 %", "ANFIS 6k, v 40 %"):
    b = a6[:5]
    C[f"{v} vs ANFIS 6k (seeds 1-5)"] = dict(median_a=float(np.median(J(v))), median_b=float(np.median(b)), p=mw(J(v), b))
# validation-to-test gap: train and validation costs fall with the budget; does the test cost follow?
for lab in F:
    F[lab]["train_val_test_median"] = [float(np.median(col(lab, "f_train"))), float(np.median(col(lab, "f_val"))), float(np.median(J(lab)))]
R["comparisons"] = C
for k, v in C.items():
    print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items() if kk != "tost"}, v.get("tost", ""))

# heterogeneous loads for the 40k families against their 6k counterparts (evaluation only)
H = {}
for lev, c in LEVELS.items():
    sc = hetero(TE, c["sigma"], c["lam"], c["a"], c["b"], c["seed"]); sim3.baseline_losses(sc)
    h = {}
    for lab in ("ANFIS 6k", "ANFIS 40k"):
        h[lab] = [metrics(eval_anfis(r["sel"], r["mask"], sc=sc), sc=sc)["J"] for r in runs_by[lab]]
    for lab in ("SOC droop 6k", "SOC droop 40k"):
        h[lab] = [metrics(sim3.evaluate("droop", sc, dp=r["sel"]), sc=sc)["J"] for r in dr_by[lab]]
    H[lev] = dict(median={k: float(np.median(v)) for k, v in h.items()},
                  p_anfis40k_vs_soc40k=mw(np.array(h["ANFIS 40k"]), np.array(h["SOC droop 40k"])),
                  p_anfis40k_vs_soc6k=mw(np.array(h["ANFIS 40k"]), np.array(h["SOC droop 6k"])),
                  p_anfis40k_vs_anfis6k_paired=wx(np.array(h["ANFIS 40k"]), np.array(h["ANFIS 6k"])), per_seed=h)
    print(lev, {k: round(v, 2) for k, v in H[lev]["median"].items()},
          "p A40/S40", round(H[lev]["p_anfis40k_vs_soc40k"], 4), "p A40/S6", round(H[lev]["p_anfis40k_vs_soc6k"], 4),
          "p A40/A6", round(H[lev]["p_anfis40k_vs_anfis6k_paired"], 4), flush=True)
R["heterogeneous"] = H
json.dump(R, open(os.path.join(OUT, "summary_r7_budget.json"), "w"), indent=1)
