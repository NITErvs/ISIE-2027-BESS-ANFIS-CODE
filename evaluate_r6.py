"""R6 (FolioReview Rev5, R1-W2 and R2-W3): does the TLW shape or its price level set the service life?
Families (warm-started PSO, filter in the loop, 6000 evaluations, seeds 1-5 share the initial swarm of each seed):
  linear (w = 1)              linf      R4
  TLW (1, 8, 5), w(0) = 1.09  tlw185f   R6
  linear x 1.84               lincf     R4
  TLW (1, 5, 3), w(0) = 1.20  warmf     R4 (the policy of the paper)
  TLW (1, 2, 1), w(0) = 2.17  tlw121f   R6
Each family is placed at its price level: the mean cost weight w over the 80 training days (the rule that gave 1.84).
Test metrics on the 48 test scenarios and the service life (SOH feedback, same day pool, cache) as in evaluate_r4.py.
Writes results/summary_r6_tlw.json."""
import json, os
import numpy as np
from scipy import stats
import model2 as m2
from evaluate_r3 import load_runs, metrics, eval_anfis, OUT
from evaluate_r4 import life, LP

SEEDS = range(1, 6)
FAM = [("Linear", "linf", "rule", "linear"), ("TLW (1, 8, 5)", "tlw185f", "PSO", "tlw:1,8,5"),
       ("Linear x1.84", "lincf", "rule", "linear_c"), ("TLW (1, 5, 3)", "warmf", "PSO", "tlw_mrl"),
       ("TLW (1, 2, 1)", "tlw121f", "PSO", "tlw:1,2,1")]

tr = m2.train_set()
soh_tr = np.asarray(tr["SOH"], float)
R = {"families": {}, "seeds": list(SEEDS)}
pts = []                                         # (level, life, J, damage) per policy, for the rank correlation
for lab, tag, alg, cm in FAM:
    runs = [r for r in load_runs(tag, alg) if r["seed"] in SEEDS]
    level = float(np.mean(m2.cost_weight(soh_tr, cm)))
    w0 = float(m2.cost_weight(np.array([1.0]), cm)[0])
    per = []
    for r in sorted(runs, key=lambda r: r["seed"]):
        m = metrics(eval_anfis(r["sel"], r["mask"]))
        key = f"R4_{tag}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}"   # evaluate_r4 key format
        lf = life(key, r["sel"], r["mask"])
        per.append(dict(seed=r["seed"], J=m["J"], damage_per_day=m["damage_per_day"], life_years=lf["years"],
                        censored=lf["censored"], life_viol_h_per_year=lf["viol_h_per_year"]))
        pts.append((level, lf["years"], m["J"], m["damage_per_day"]))
    med = {k: float(np.median([p[k] for p in per])) for k in ("J", "damage_per_day", "life_years")} if per else {}
    rng = {k: [float(min(p[k] for p in per)), float(max(p[k] for p in per))] for k in ("J", "life_years")} if per else {}
    R["families"][lab] = dict(tag=tag, cost_mode=cm, level=level, w0=w0, n=len(per), median=med, range=rng, per_seed=per)
    print(f"{lab:15s} level {level:5.3f} w0 {w0:5.3f} n {len(per)}  " +
          (f"J {med['J']:6.2f}  dmg {med['damage_per_day']*1e4:5.2f}e-4  life {med['life_years']:5.2f} y  "
           f"range {rng['life_years'][0]:.1f}-{rng['life_years'][1]:.1f}" if per else "(no runs yet)"))

if len(pts) >= 10:
    a = np.array(pts)
    R["spearman_level_life"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(a[:, 0], a[:, 1]))), n=len(a))
    R["spearman_level_J"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(a[:, 0], a[:, 2]))), n=len(a))
    R["spearman_level_damage"] = dict(zip(("rho", "p"), map(float, stats.spearmanr(a[:, 0], a[:, 3]))), n=len(a))
    print("Spearman level-life", R["spearman_level_life"], " level-J", R["spearman_level_J"])
# same level, different shape: TLW (1, 5, 3) against the constant 1.84 on the same five seeds (paired)
F = R["families"]
if F["TLW (1, 5, 3)"]["n"] and F["Linear x1.84"]["n"]:
    x = [p["life_years"] for p in F["TLW (1, 5, 3)"]["per_seed"]]; y = [p["life_years"] for p in F["Linear x1.84"]["per_seed"]]
    R["same_level_life_diff"] = dict(median_diff=float(np.median(np.array(x) - np.array(y))), n_tlw_longer=int(sum(a > b for a, b in zip(x, y))))
json.dump(R, open(os.path.join(OUT, "summary_r6_tlw.json"), "w"), indent=1)
