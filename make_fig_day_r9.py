"""R9 day figure: the R6 figure (make_fig2_r6.py) taller and with one-line axis labels, for legibility; same data.
R6 notes: as make_fig2_r4.py, with the SOC-restoring droop (median seed by validation cost, the rule used for the
ANFIS) in place of the voltage-only tuned droop (FolioReview Rev5, Q4/Q6)."""
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                            "legend.fontsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                            "xtick.direction": "out", "ytick.direction": "out", "legend.frameon": False,
                            "savefig.dpi": 400, "savefig.bbox": "tight"})
from model2 import P
import sim3
from evaluate_r3 import load_runs, median_run, eval_anfis, TE, OUT, FIG, S_FIG, COL
import glob

s3 = json.load(open(os.path.join(OUT, "summary_r3.json")))
recs = {"No BESS": sim3.evaluate("none", TE, rec=True),
        }
socruns = [dict(seed=int(f.rsplit("_s", 1)[1].split(".")[0]), sel=np.load(f)["sel"], fsel=float(np.load(f)["fsel"]))
           for f in sorted(glob.glob(os.path.join(OUT, "droopsoc_s*.npz")))]
soc_rep = median_run(socruns)
recs["SOC-restoring droop"] = sim3.evaluate("droop", TE, dp=soc_rep["sel"], rec=True)
d = np.load(os.path.join(OUT, "mpc_oracle.npz"), allow_pickle=True)
COL = dict(COL, **{"SOC-restoring droop": "#b2182b"})
recs["MPC oracle"] = sim3.evaluate("schedule", TE, sched=(d["P"], d["Q"]), rec=True)
rep = median_run(load_runs("warmf", "PSO"))
recs["ANFIS, LSE + PSO"] = eval_anfis(rep["sel"], rec=True)
h = np.arange(P["T"]) / 60
fig, ax = plt.subplots(3, 1, figsize=(3.45, 2.1), sharex=True)
for nm, o in recs.items():
    ax[0].plot(h, o["V"][0, S_FIG], color=COL.get(nm, "k"), label=nm, lw=0.9)
    if nm != "No BESS":
        ax[1].plot(h, o["Pb"][0, S_FIG], color=COL.get(nm, "k"), lw=0.9)
        ax[1].plot(h, o["Qb"][0, S_FIG], color=COL.get(nm, "k"), ls=":", lw=0.9)
        ax[2].plot(h, o["SOC"][0, S_FIG], color=COL.get(nm, "k"), lw=0.9)
ax[0].axhline(P["Vmin"], color="k", ls="--", lw=0.6)
ax[0].set_ylabel("$V_{18}$ (pu)")
ax[0].plot([], [], color="0.3", ls="-", lw=0.9, label="$P_b$ (solid)")
ax[0].plot([], [], color="0.3", ls=":", lw=0.9, label="$Q_b$ (dotted)")
ax[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.45, 1.0), handlelength=1.4, columnspacing=0.8, borderaxespad=0.2)
ax[1].axhline(0.0, color="0.75", lw=0.5, zorder=0)
ax[1].set_ylabel("$P_b$, $Q_b$ (pu)")
ax[1].set_ylim(-0.3, 0.65); ax[1].set_yticks([-0.2, 0.2, 0.6])
for y in (P["SOC_min"], P["SOC_max"]):
    ax[2].axhline(y, color="k", ls="--", lw=0.6)
ax[2].set_ylim(0, 1); ax[2].set_yticks([0.1, 0.5, 0.9]); ax[2].set_ylabel("SOC")
ax[2].set_xlabel("Hour of day"); ax[2].set_xticks(range(0, 25, 4)); ax[2].set_xlim(0, 24)
fig.align_ylabels(ax); fig.tight_layout(h_pad=0.4, pad=0.2)
# Methods: fig_day_r9.pdf, fig_day_r9.png
# 1. Hottest test day at SOH 0.92 (test scenario S_FIG), simulated with the exact AC power flow at 1-min steps.
# 2. Controllers: no BESS; the SOC-restoring droop of median validation cost over its ten seeds; the MPC oracle schedule replayed through the
#    same simulator and filter; the median-seed LSE-started ANFIS-PSO trained and run with its output filter (R4).
# 3. Top: voltage at bus 18 and the 0.95-pu limit; middle: battery active (solid) and reactive (dotted) power on the
#    1-MVA base; bottom: state of charge and the SOC window.
fig.savefig(os.path.join(FIG, "fig_day_r9.pdf"), pad_inches=0.02); fig.savefig(os.path.join(FIG, "fig_day_r9.png"), dpi=220, pad_inches=0.02)
plt.close(fig)
json.dump({k: dict(soc_min=float(v["SOC"][0, S_FIG].min()), soc_end=float(v["SOC"][0, S_FIG][-1])) for k, v in recs.items() if k != "No BESS"},
          open(os.path.join(OUT, "fig_day_r9.json"), "w"), indent=1)
print("seed", rep["seed"], "Qmax ANFIS", float(recs["ANFIS, LSE + PSO"]["Qb"][0, S_FIG].max()),
      "SOC min/end", float(recs["ANFIS, LSE + PSO"]["SOC"][0, S_FIG].min()), float(recs["ANFIS, LSE + PSO"]["SOC"][0, S_FIG][-1]),
      "SOC droop seed", soc_rep["seed"], "SOC droop SOC min/end", float(recs["SOC-restoring droop"]["SOC"][0, S_FIG].min()),
      float(recs["SOC-restoring droop"]["SOC"][0, S_FIG][-1]),
      "MPC SOC min/end", float(recs["MPC oracle"]["SOC"][0, S_FIG].min()), float(recs["MPC oracle"]["SOC"][0, S_FIG][-1]),
      "Vmin", {k: float(v["V"][0, S_FIG].min()) for k, v in recs.items()},
      "Qmax SOC droop", float(recs["SOC-restoring droop"]["Qb"][0, S_FIG].max()))
