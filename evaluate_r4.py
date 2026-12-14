"""R4 evaluation: policies retrained with the output filter in the training loop (alpha_out = 0.34) against the
R3 policies (filter added after training). Same test days, same simulator, same metrics and same service-life
procedure as evaluate_r3.py / evaluate_r3b.py. Families (all warm-started PSO, 6000 evaluations):
  R3: warm (TLW), lin, linc, nosoh, nof            R4: warmf, linf, lincf, nosohf, noff
Writes results/summary_r4.json (per-seed metrics, chatter, service life). Statistics are in analyze_r4.py."""
import json, os, sys, time
import numpy as np
import model2 as m2
from model2 import P
import sim3
import fastsim2 as fs
from evaluate_r3 import load_runs, metrics, eval_anfis, chatter, TE, OUT, ALPHA_OUT

FAM = {  # label: (tag, alg, life-key prefix for the R3 cache or None)
    "R3 TLW": ("warm", "PSO", "TLW"), "R3 Linear": ("lin", "rule", "Linear"), "R3 Linear x1.84": ("linc", "rule", "Linear x1.84"),
    "R3 No SOH": ("nosoh", "rule", "nosoh"), "R3 No f": ("nof", "rule", "nof"),
    "R4 TLW": ("warmf", "PSO", None), "R4 Linear": ("linf", "rule", None), "R4 Linear x1.84": ("lincf", "rule", None),
    "R4 No SOH": ("nosohf", "rule", None), "R4 No f": ("noff", "rule", None)}
LP = f"_lp{ALPHA_OUT:g}"
LIFE_CACHE = os.path.join(OUT, "life_cache.json")
_LC = json.load(open(LIFE_CACHE)) if os.path.exists(LIFE_CACHE) else {}


def _life(theta, mask, years=80, seed=777, chunk=30):
    """Identical to evaluate_r3b._life for ANFIS policies (SOH feedback, random days, 80-year cap)."""
    rng = np.random.default_rng(seed)
    pool = m2.make_set(seed, 36, 24, soh_levels=[1.0])
    soh, day, viol, lw, closs = 1.0, 0, 0.0, 0.0, 0.0
    while soh > P["SOH_EOL"] and day < years * 365:
        idx = rng.integers(0, pool["mult"].shape[0], chunk)
        sc = {k: pool[k][idx] for k in ("mult", "Tamb", "f", "hot")}
        sc["SOH"] = np.full(chunk, soh)
        o = eval_anfis(theta, mask=mask, sc=sc)
        r = o["res"][0]
        soh -= (1.0 - P["SOH_EOL"]) * r[:, fs.R_DELTA].sum()
        viol += r[:, fs.R_MBPCC].sum(); lw += r[:, fs.R_MBLW].sum(); closs += o["closs"][0].sum()
        day += chunk
    yrs = day / 365.0
    return dict(years=yrs if soh <= P["SOH_EOL"] else float(years), censored=bool(soh > P["SOH_EOL"]),
                viol_h_per_year=viol / 60.0 / yrs, lw_h_per_year=lw / 60.0 / yrs, loss_usd_per_year=closs / yrs)


def life(key, theta, mask):
    if key in _LC:
        return dict(_LC[key])
    out = _life(theta, mask)
    _LC[key] = out
    json.dump(_LC, open(LIFE_CACHE, "w"), indent=1)
    return out


if __name__ == "__main__":
    do_life = "--nolife" not in sys.argv
    S = {}
    t0 = time.time()
    for lab, (tag, alg, lp) in FAM.items():
        runs = load_runs(tag, alg)
        per = []
        for r in runs:
            m = metrics(eval_anfis(r["sel"], r["mask"]))
            m.update(seed=r["seed"], train_J=r["fbest"], val_J=r["fsel"], time=r["time"])
            Qf = eval_anfis(r["sel"], r["mask"], rec=True, filt=True)["Qb"][0]
            Qu = eval_anfis(r["sel"], r["mask"], rec=True, filt=False)["Qb"][0]
            m["chatter_filtered"] = chatter(Qf); m["chatter_unfiltered"] = chatter(Qu)
            per.append(m)
        S[lab] = dict(tag=tag, n=len(per), per_seed=per)
        print(f"{lab:18s} n={len(per):2d} medJ {np.median([p['J'] for p in per]):7.3f}  [{time.time()-t0:5.0f} s]", flush=True)
    json.dump(S, open(os.path.join(OUT, "summary_r4_metrics.json"), "w"), indent=1, default=float)
    if do_life:
        for lab, (tag, alg, lp) in FAM.items():
            runs = {r["seed"]: r for r in load_runs(tag, alg)}
            for per in S[lab]["per_seed"]:
                r = runs[per["seed"]]
                key = (f"{lp}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}" if lp is not None and lp in ("TLW", "Linear", "Linear x1.84")
                       else f"{lp}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}" if lp is not None
                       else f"R4_{tag}_s{r['seed']}_{float(np.sum(r['sel'])):.9g}{LP}")
                L = life(key, r["sel"], r["mask"])
                per.update({f"life_{k}": v for k, v in L.items()})
            print(f"{lab:18s} life median {np.median([p['life_years'] for p in S[lab]['per_seed']]):6.2f} y  [{time.time()-t0:5.0f} s]", flush=True)
            json.dump(S, open(os.path.join(OUT, "summary_r4.json"), "w"), indent=1, default=float)
    print("done", time.time() - t0, flush=True)
