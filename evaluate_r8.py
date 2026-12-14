"""R8: the 40 000-evaluation ANFIS trained with a penalty on the visited loop gain (tag warmf40kg: gain_cap 4.0, w_gain 10,
gain checked every 5 min of the training days). Same test, life, heterogeneous-load and stability evaluation as R7
(evaluate_r7.py, stability_r7.py); the penalty is a training term only, so every test J here is unpenalized.

Compares, seed by seed where the seeds match, with the unconstrained 40k policies (warmf40k) and with the SOC-restoring
droop (6k and 40k). Uses the R7 summaries for those families (no recomputation). Works with any subset of seeds 1-10.
Writes results/summary_r8.json."""
import json, os
import numpy as np
from scipy import stats
import sim3
from evaluate_r3 import load_runs, metrics, eval_anfis, TE, OUT, chatter
from evaluate_r4 import life as life_anfis, LP
from hetero_r5 import LEVELS, hetero
from stability_r7 import visited_gain, ALPHA_OUT

TAG = "warmf40kg"
LIM = 2 / ALPHA_OUT - 1
R7 = json.load(open(os.path.join(OUT, "summary_r7_budget.json")))
S7 = json.load(open(os.path.join(OUT, "stability_r7.json")))
F7 = R7["families"]

runs = sorted(load_runs(TAG, "PSO"), key=lambda r: r["seed"])
if not runs:
    raise SystemExit(f"no {TAG}_PSO_s*.npz in {OUT}")
per = []
for r in runs:
    o = eval_anfis(r["sel"], r["mask"], rec=True)
    m = metrics(o)
    d = np.load(os.path.join(OUT, f"{TAG}_PSO_s{r['seed']}.npz"))
    vh = np.asarray(d["val_hist"])
    lf = life_anfis(f"R8_{TAG}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}", r["sel"], r["mask"])
    G = visited_gain(r["sel"], r["mask"], o)
    per.append(dict(seed=r["seed"], J=m["J"], damage_per_day=m["damage_per_day"], pcc_below_hot=m["pcc_below_hot"],
                    f_train=float(d["fbest"]), f_val=float(d["fsel"]), sel_eval=int(vh[np.argmin(vh[:, 1]), 0]),
                    life_years=lf["years"], gain_max=float(G.max()), frac_gt_lim=float((G > LIM).mean()),
                    chatter_filtered=chatter(o["Qb"][0])))
    p = per[-1]
    print(f"s{p['seed']:2d}  J {p['J']:6.2f}  life {p['life_years']:5.2f}  max G {p['gain_max']:5.2f}  "
          f"frac>lim {p['frac_gt_lim']:.4f}  chatter {p['chatter_filtered']:.4f}", flush=True)

seeds = [p["seed"] for p in per]
col = lambda rows, k: np.array([q[k] for q in rows])
med = {k: float(np.median(col(per, k))) for k in per[0] if k != "seed"}
out = dict(tag=TAG, n=len(per), seeds=seeds, gain_cap=4.0, w_gain=10.0, limit=LIM, median=med, per_seed=per)


def r7_seeds(lab, k):
    d = {q["seed"]: q[k] for q in F7[lab]["per_seed"]}
    return np.array([d[s] for s in seeds])


def mw(a, b):
    return float(stats.mannwhitneyu(a, b, method="exact").pvalue)


def wx(a, b):
    return float(stats.wilcoxon(a, b).pvalue) if len(a) >= 5 else float("nan")


Jg = col(per, "J")
J40 = r7_seeds("ANFIS 40k", "J")
s40 = {q["seed"]: q for q in S7["warmf40k"]}
C = {}
C["vs ANFIS 40k (paired, same seeds)"] = dict(
    median_g=float(np.median(Jg)), median_40k=float(np.median(J40)), diff_median=float(np.median(Jg - J40)),
    n_higher=int((Jg > J40).sum()), p=wx(Jg, J40),
    life_g=float(np.median(col(per, "life_years"))), life_40k=float(np.median(r7_seeds("ANFIS 40k", "life_years"))),
    p_life=wx(col(per, "life_years"), r7_seeds("ANFIS 40k", "life_years")),
    gain_max_40k=[s40[s]["max"] for s in seeds], frac_gt_lim_40k=[s40[s]["frac_gt_lim"] for s in seeds],
    chatter_40k_median=float(np.median([s40[s]["chatter_filtered"] for s in seeds])),
    n_seeds_over_lim_g=int((col(per, "frac_gt_lim") > 0).sum()), n_seeds_over_lim_40k=int(sum(s40[s]["frac_gt_lim"] > 0 for s in seeds)))
for dl in ("SOC droop 6k", "SOC droop 40k"):
    b = np.array([q["J"] for q in F7[dl]["per_seed"]])
    C[f"vs {dl} (all droop seeds)"] = dict(median_g=float(np.median(Jg)), median_droop=float(np.median(b)), p=mw(Jg, b),
                                          n_g_below_all=int((Jg < b.min()).sum()),
                                          p_life=mw(col(per, "life_years"), np.array([q["life_years"] for q in F7[dl]["per_seed"]])))
a6 = r7_seeds("ANFIS 6k", "J")
C["vs ANFIS 6k (paired, same seeds)"] = dict(median_6k=float(np.median(a6)), n_lower=int((Jg < a6).sum()), p=wx(Jg, a6))
out["comparisons"] = C
for k, v in C.items():
    print(k, {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()})

H = {}
for lev, c in LEVELS.items():
    sc = hetero(TE, c["sigma"], c["lam"], c["a"], c["b"], c["seed"]); sim3.baseline_losses(sc)
    hg = np.array([metrics(eval_anfis(r["sel"], r["mask"], sc=sc), sc=sc)["J"] for r in runs])
    h7 = R7["heterogeneous"][lev]
    a40 = np.array(h7["per_seed"]["ANFIS 40k"])[[s - 1 for s in seeds]]
    dr = np.array(h7["per_seed"]["SOC droop 40k"])
    H[lev] = dict(median_g=float(np.median(hg)), median_40k_same_seeds=float(np.median(a40)), median_droop40k=float(np.median(dr)),
                  p_g_vs_droop40k=mw(hg, dr), p_g_vs_40k_paired=wx(hg, a40), per_seed=hg.tolist())
    print(lev, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in H[lev].items() if k != "per_seed"}, flush=True)
out["heterogeneous"] = H
json.dump(out, open(os.path.join(OUT, "summary_r8.json"), "w"), indent=1)
print("median", {k: round(v, 4) for k, v in med.items()})
