"""R2 evaluation on the unseen test days (exact AC power flow on the IEEE 33-bus feeder).
Works with whatever runs exist (partial results while the queue is running).
Writes results/summary_r2.json and figures/fig2_day_r2.*, figures/fig3_conv_r2.*"""
import glob, json, os, sys
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42   # TrueType fonts (IEEE PDF eXpress)
import matplotlib.ticker
import model2 as m2
from model2 import P
import sim3
import fastsim2 as fs
from anfis import ANFISSpec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
FIG = os.path.join(HERE, "figures")
os.makedirs(FIG, exist_ok=True)
SPEC = ANFISSpec(R=12)
TE = m2.test_set()
HOT = TE["hot"]
LEVELS = [1.00, 0.92, 0.84]
S_FIG = 8 * 3 + 1                     # first hot test day at SOH 0.92
COL = {"No BESS": "0.55", "Droop (standard)": "#e08214", "Droop (tuned)": "#b2182b",
       "MPC oracle": "#542788", "MPC receding": "#8073ac",
       "ANFIS-MPA": "#2166ac", "ANFIS-PSO": "#1b7837", "ANFIS, LSE + PSO": "#1b7837"}


def load_runs(tag, alg="*"):
    runs = []
    for f in sorted(glob.glob(os.path.join(OUT, f"{tag}_{alg}_s*.npz"))):
        d = np.load(f, allow_pickle=True)
        seed = int(f.rsplit("_s", 1)[1].split(".")[0])
        runs.append(dict(seed=seed, sel=d["sel"], best=d["best"], fbest=float(d["fbest"]),
                         fsel=float(d["fsel"]), hist=d["hist"], val_hist=d["val_hist"],
                         mask=d["mask"] if "mask" in d else np.ones(5), time=float(d["time"]),
                         alg=str(d["alg_used"]) if "alg_used" in d else alg, file=f))
    return sorted(runs, key=lambda r: r["seed"])


def median_run(runs, key="fsel"):
    order = sorted(runs, key=lambda r: r[key])
    return order[(len(order) - 1) // 2]


def metrics(o, sc=TE, m=0):
    r = o["res"][m]
    hot = sc["hot"]
    d = r[:, fs.R_DELTA]
    out = dict(
        J=float(o["J"][m].mean()), JV=float(o["JV"][m].mean()), Jd=float(o["Jd"][m].mean()),
        Jf=float(o["Jf"][m].mean()), JE=float(o["JE"][m].mean()),
        pcc_below_normal=float(r[~hot, fs.R_MBPCC].mean()), pcc_below_hot=float(r[hot, fs.R_MBPCC].mean()),
        lw_below_normal=float(r[~hot, fs.R_MBLW].mean()), lw_below_hot=float(r[hot, fs.R_MBLW].mean()),
        vmin_pcc=float(r[:, fs.R_VMINPCC].min()), vmin_feeder=float(r[:, fs.R_VMINF].min()),
        vmax_feeder=float(r[:, fs.R_VMAXF].max()),
        damage_per_day=float(d.mean()), efc_per_day=float(r[:, fs.R_EP].mean() / (2 * P["E_nom"])),
        deg_cost=float(o["cost"][m].mean()), loss_cost=float(o["closs"][m].mean()),
        feeder_losses=float(r[:, fs.R_LOSSF].mean()), conv_losses=float(r[:, fs.R_LOSSI].mean()),
        eq_per_day=float(r[:, fs.R_EQ].mean()), dsoc_T=float(np.abs(r[:, fs.R_SOCT] - P["SOC0"]).mean()),
        nramp=float(r[:, fs.R_NRAMP].mean()), nbad=float(r[:, fs.R_NBAD].sum()))
    if len(d) == 48:
        lv = [float(d[i::3].mean()) for i in range(3)]
        out["damage_by_soh"] = lv
        out["ratio_084_100"] = lv[2] / lv[0] if lv[0] > 0 else float("nan")
    return out


def eval_anfis(theta, mask=None, rec=False, sc=TE, **kw):
    return sim3.evaluate("anfis", sc, SPEC, np.atleast_2d(theta), mask=mask, rec=rec, **kw)


def summarise(runs, sc=TE):
    per = []
    for r in runs:
        mt = metrics(eval_anfis(r["sel"], r["mask"], sc=sc))
        mt.update(seed=r["seed"], train_J=r["fbest"], val_J=r["fsel"], time=r["time"])
        per.append(mt)
    keys = [k for k in per[0] if isinstance(per[0][k], float)]
    med = {k: float(np.median([p[k] for p in per])) for k in keys}
    q1 = {k: float(np.percentile([p[k] for p in per], 25)) for k in keys}
    q3 = {k: float(np.percentile([p[k] for p in per], 75)) for k in keys}
    return dict(n=len(per), per_seed=per, median=med, q1=q1, q3=q3)


def holm(ps):
    ps = np.asarray(ps, float); m = len(ps); order = np.argsort(ps); adj = np.empty(m); run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (m - i) * ps[j])); adj[j] = run
    return adj.tolist()


if __name__ == "__main__":
    S = {}
    # ---------------- baselines
    S["baselines"] = {"No BESS": metrics(sim3.evaluate("none", TE)),
                      "Droop (standard)": metrics(sim3.evaluate("droop", TE))}
    dr = []
    for f in sorted(glob.glob(os.path.join(OUT, "droop_s*.npz"))):
        d = np.load(f)
        dr.append(dict(seed=int(f.rsplit("_s", 1)[1].split(".")[0]), sel=d["sel"], fsel=float(d["fsel"]),
                       fbest=float(d["fbest"])))
    if dr:
        # deployed droop = lowest validation cost (used for Fig. 2, the LSE start, the fallback and its life);
        # the comparison uses the column-wise medians over the seeds, as for the ANFIS (Delos I1)
        best_dr = min(dr, key=lambda r: r["fsel"])
        mt = metrics(sim3.evaluate("droop", TE, dp=best_dr["sel"]))
        per = []
        for r in dr:
            m_ = metrics(sim3.evaluate("droop", TE, dp=r["sel"]))
            m_.update(seed=r["seed"], val_J=r["fsel"], train_J=r["fbest"], params=r["sel"].tolist())
            per.append(m_)
        mt.update(seed=best_dr["seed"], params=best_dr["sel"].tolist(),
                  all_seeds=[dict(seed=q["seed"], val_J=q["val_J"], train_J=q["train_J"], test_J=q["J"]) for q in per])
        S["baselines"]["Droop (tuned)"] = mt
        num = [k for k, v in per[0].items() if isinstance(v, (int, float)) and k not in ("seed",)]
        md = {k: float(np.median([q[k] for q in per])) for k in num}
        md["damage_by_soh"] = np.median(np.array([q["damage_by_soh"] for q in per]), 0).tolist()
        S["baselines"]["Droop (tuned, median)"] = md
        S["droop_tuned_seeds"] = per
    for name, fn in (("MPC oracle", "mpc_oracle.npz"), ("MPC receding", "mpc_rh.npz")):
        p = os.path.join(OUT, fn)
        if os.path.exists(p):
            d = np.load(p, allow_pickle=True)
            o = sim3.evaluate("schedule", TE, sched=(d["P"], d["Q"]))   # replay again: same code path
            S["baselines"][name] = metrics(o)
    # ---------------- ANFIS main runs
    S["main"] = {}
    VARIANTS = (("MPA", "main", "MPA"), ("PSO", "main", "PSO"), ("PSO-warm", "warm", "PSO"))
    for lab, tag, a in VARIANTS:
        runs = load_runs(tag, a)
        if runs:
            S["main"][lab] = summarise(runs)
            S["main"][lab]["median_seed"] = median_run(runs)["seed"]
            S["main"][lab]["best_val_seed"] = min(runs, key=lambda r: r["fsel"])["seed"]
            if "Droop (tuned)" in S["baselines"]:
                jd = S["baselines"]["Droop (tuned)"]["J"]
                js = np.array([p["J"] for p in S["main"][lab]["per_seed"]])
                jds = np.array([q["J"] for q in S["droop_tuned_seeds"]])
                S["main"][lab]["n_better_than_tuned_droop"] = int((js < jd).sum())
                S["main"][lab]["n_below_all_droop_seeds"] = int((js < jds.min()).sum())
                if len(js) >= 5:
                    # one-sample signed-rank test against the deployed droop (secondary) and
                    # exact Mann-Whitney test of the ten ANFIS seeds against the five droop seeds (primary)
                    S["main"][lab]["p_vs_tuned_droop"] = float(stats.wilcoxon(js - jd).pvalue)
                    S["main"][lab]["p_mw_vs_droop_seeds"] = float(stats.mannwhitneyu(js, jds, method="exact").pvalue)
                # decomposition of the advantage over the median tuned droop (medians of the differences)
                dmed = S["baselines"]["Droop (tuned, median)"]
                comp = lambda m: dict(V=20 * m["JV"], d=m["Jd"], f=m["Jf"], E=100 * m["JE"], J=m["J"])
                cd = comp(dmed); ca = [comp(p) for p in S["main"][lab]["per_seed"]]
                S["main"][lab]["advantage_vs_droop_median"] = {k: float(np.median([cd[k] - c[k] for c in ca])) for k in cd}
    def mw(a, b, k):
        return float(stats.mannwhitneyu([p[k] for p in S["main"][a]["per_seed"]], [p[k] for p in S["main"][b]["per_seed"]],
                                        method="exact").pvalue)
    for a, b in (("MPA", "PSO"), ("PSO", "PSO-warm")):
        if a in S["main"] and b in S["main"] and min(S["main"][a]["n"], S["main"][b]["n"]) >= 2:
            S[f"{a}_vs_{b}"] = {k: mw(a, b, k) for k in ("train_J", "val_J", "J", "damage_per_day")}
    # fraction of the oracle benefit
    if "MPC oracle" in S["baselines"]:
        J0 = S["baselines"]["No BESS"]["J"]; Jo = S["baselines"]["MPC oracle"]["J"]
        frac = {k: (J0 - v["J"]) / (J0 - Jo) for k, v in S["baselines"].items()}
        for a in S["main"]:
            frac[f"ANFIS-{a} (median)"] = (J0 - S["main"][a]["median"]["J"]) / (J0 - Jo)
        S["oracle_fraction"] = frac
    # ---------------- figure 2: representative day
    recs = {"No BESS": sim3.evaluate("none", TE, rec=True)}
    if "Droop (tuned)" in S["baselines"]:
        recs["Droop (tuned)"] = sim3.evaluate("droop", TE, dp=np.array(S["baselines"]["Droop (tuned)"]["params"]), rec=True)
    else:
        recs["Droop (standard)"] = sim3.evaluate("droop", TE, rec=True)
    if os.path.exists(os.path.join(OUT, "mpc_oracle.npz")):
        d = np.load(os.path.join(OUT, "mpc_oracle.npz"), allow_pickle=True)
        recs["MPC oracle"] = sim3.evaluate("schedule", TE, sched=(d["P"], d["Q"]), rec=True)
    best_alg = None
    if S["main"]:
        best_alg = min(S["main"], key=lambda a: S["main"][a]["median"]["val_J"])
        tg = "warm" if best_alg == "PSO-warm" else "main"; al = "PSO" if best_alg == "PSO-warm" else best_alg
        rr = [r for r in load_runs(tg, al) if r["seed"] == S["main"][best_alg]["median_seed"]][0]
        recs["ANFIS, LSE + PSO" if best_alg == "PSO-warm" else f"ANFIS-{best_alg}"] = eval_anfis(rr["sel"], rec=True)
    S["fig2"] = dict(scenario=S_FIG, controllers=list(recs), anfis_alg=best_alg)
    h = np.arange(P["T"]) / 60
    fig, ax = plt.subplots(3, 1, figsize=(3.45, 2.55), sharex=True)
    for nm, o in recs.items():
        ax[0].plot(h, o["V"][0, S_FIG], color=COL.get(nm, "k"), label=nm, lw=0.9)
        if nm != "No BESS":
            ax[1].plot(h, o["Pb"][0, S_FIG], color=COL.get(nm, "k"), lw=0.9)
            ax[1].plot(h, o["Qb"][0, S_FIG], color=COL.get(nm, "k"), ls=":", lw=0.9)
            ax[2].plot(h, o["SOC"][0, S_FIG], color=COL.get(nm, "k"), lw=0.9)
    ax[0].axhline(P["Vmin"], color="k", ls="--", lw=0.6)
    ax[0].set_ylabel("$V_{18}$\n(pu)", fontsize=7.5)
    ax[0].plot([], [], color="0.3", ls="-", lw=0.9, label="$P_b$ (solid)")
    ax[0].plot([], [], color="0.3", ls=":", lw=0.9, label="$Q_b$ (dotted)")
    ax[0].legend(ncol=3, fontsize=6.0, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.4,
                 columnspacing=0.8, borderaxespad=0.2)
    ax[1].axhline(0.0, color="0.75", lw=0.5, zorder=0)
    ax[1].set_ylabel("$P_b$, $Q_b$\n(pu)", fontsize=7.5)
    for y in (P["SOC_min"], P["SOC_max"]):
        ax[2].axhline(y, color="k", ls="--", lw=0.6)
    ax[2].set_ylim(0, 1); ax[2].set_yticks([0.1, 0.5, 0.9]); ax[2].set_ylabel("SOC\n(pu)", fontsize=7.5)
    ax[2].set_xlabel("Hour of day"); ax[2].set_xticks(range(0, 25, 4)); ax[2].set_xlim(0, 24)
    fig.align_ylabels(ax); fig.tight_layout(h_pad=0.4)
    fig.savefig(os.path.join(FIG, "fig2_day_r2.pdf")); fig.savefig(os.path.join(FIG, "fig2_day_r2.png"), dpi=200)
    plt.close(fig)
    # ---------------- figure 3: convergence (training cost) with validation checks
    fig, ax = plt.subplots(figsize=(3.45, 1.5))
    COLC = {"MPA": "#2166ac", "PSO": "#b8860b", "PSO-warm": COL["ANFIS-PSO"]}
    for a, tg, al in (("MPA", "main", "MPA"), ("PSO", "main", "PSO"), ("PSO-warm", "warm", "PSO")):
        runs = load_runs(tg, al)
        if not runs:
            continue
        grid = np.arange(0, 6001, 60)
        Y = np.array([np.interp(grid, r["hist"][:, 0], r["hist"][:, 1], left=np.nan) for r in runs])
        med = np.nanmedian(Y, 0); lo = np.nanpercentile(Y, 25, 0); hi = np.nanpercentile(Y, 75, 0)
        c = COLC[a]
        lab = "PSO, LSE start" if a == "PSO-warm" else a
        ax.plot(grid, med, color=c, label=f"{lab}", lw=1.2)
        ax.fill_between(grid, lo, hi, color=c, alpha=0.2, lw=0)
        Yv = np.array([np.interp(grid, r["val_hist"][:, 0], r["val_hist"][:, 1], left=np.nan) for r in runs
                       if len(r["val_hist"])])
        if len(Yv):
            ax.plot(grid, np.nanmedian(Yv, 0), color=c, ls="--", lw=0.9)
    ax.plot([], [], color="0.4", lw=0.9, label="training"); ax.plot([], [], color="0.4", ls="--", lw=0.9, label="validation")
    ax.set_yscale("log"); ax.set_xlabel("Fitness evaluations"); ax.set_ylabel("Cost $J$")
    ax.set_ylim(17, 120)
    ax.set_yticks([20, 30, 40, 60, 100]); ax.set_yticklabels(["20", "30", "40", "60", "100"])
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.legend(fontsize=6.2, ncol=3, frameon=False, loc="upper right", handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig3_conv_r2.pdf")); fig.savefig(os.path.join(FIG, "fig3_conv_r2.png"), dpi=200)
    plt.close(fig)
    json.dump(S, open(os.path.join(OUT, "summary_r2.json"), "w"), indent=1, default=float)
    # short console report
    for k, v in S["baselines"].items():
        print(f"{k:18s} J {v['J']:7.2f} | PCC below n/h {v['pcc_below_normal']:5.0f}/{v['pcc_below_hot']:5.0f} | "
              f"lw below n/h {v['lw_below_normal']:4.0f}/{v['lw_below_hot']:4.0f} | dmg {v['damage_per_day']*1e4:.2f}e-4 "
              f"EFC {v['efc_per_day']:.2f} | loss USD {v['loss_cost']:6.1f} | Vmin {v['vmin_pcc']:.3f}")
    for a, v in S["main"].items():
        md = v["median"]
        print(f"ANFIS-{a} n={v['n']} better-than-tuned-droop={v.get('n_better_than_tuned_droop')} p={v.get('p_vs_tuned_droop', float('nan')):.4f} J {md['J']:7.2f} [{v['q1']['J']:.2f},{v['q3']['J']:.2f}] | PCC below n/h "
              f"{md['pcc_below_normal']:5.0f}/{md['pcc_below_hot']:5.0f} | lw {md['lw_below_normal']:4.0f}/{md['lw_below_hot']:4.0f} | "
              f"dmg {md['damage_per_day']*1e4:.2f}e-4 EFC {md['efc_per_day']:.2f} | loss USD {md['loss_cost']:6.1f} | "
              f"train {md['train_J']:.3f} val {md['val_J']:.3f}")
    for k in ("MPA_vs_PSO", "PSO_vs_PSO-warm"):
        if k in S:
            print(k, {kk: round(vv, 4) for kk, vv in S[k].items()})
    if "oracle_fraction" in S:
        print("fraction of oracle benefit:", {k: round(v, 3) for k, v in S["oracle_fraction"].items()})
