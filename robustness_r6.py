"""R6: as robustness_r5.py with ten seeds of each droop (R6 runs 6-10). R5 robustness test (FolioReview Rev4, R1-W2): heterogeneous, branch-level load variations on the 48 test days.
Evaluation only: the policies trained on the homogeneous benchmark (R4, filter in the loop) are NOT retrained.
Load model: bus i in zone z(i) draws xi_t * h_{z,t} * (P_i^0 + j Q_i^0), where xi_t is the scenario's common multiplier
(unchanged) and, per zone and scenario, h_{z,t} = 1 + x_{z,t} + spikes_{z,t}:
  x: AR(1) at 1-min steps with coefficient 0.98 and stationary standard deviation sigma;
  spikes: Poisson(lam) events per zone and day, start uniform, duration U[15, 60] min, height U[a, b] (rectangular).
Zones (0-based buses): trunk 1-5, trunk 6-11, trunk 12-17, lateral 18-21, lateral 22-24, lateral 25-32.
Levels: 'moderate' (sigma 0.05, lam 2, spikes 15-20 %, as asked by the review) and 'strong' (sigma 0.10, lam 3, 30-40 %).
Also: false alarms of the escalation with the directional check (eps 1.01, vdir 0.965) and sign-inversion detection.
Writes results/robustness_r6.json."""
import json, os, time
import numpy as np
from scipy import stats
import model2 as m2
from model2 import P
import sim3
import fastsim2 as fs
from evaluate_r3 import load_runs, metrics, eval_anfis, TE, OUT

T0 = time.time()
from hetero_r5 import ZONES, LEVELS, hetero


s3 = json.load(open(os.path.join(OUT, "summary_r3.json")))
s4b = json.load(open(os.path.join(OUT, "summary_r4b.json")))
DPF = np.array(s3["baselines"]["Droop (tuned)"]["params"])
ESC_D = dict(sim3.ESC, eps=s4b["escalation"]["eps"], pdir=1.0, vdir=s4b["directional"]["vdir"])
pol = {"Droop (tuned)": [np.load(os.path.join(OUT, f"droop_s{s}.npz"))["sel"] for s in range(1, 11)],
       "Droop (SOC-restoring)": [np.load(os.path.join(OUT, f"droopsoc_s{s}.npz"))["sel"] for s in range(1, 11)]}
anf = {"ANFIS (R4)": load_runs("warmf", "PSO"), "Linear x1.84 (R4)": load_runs("lincf", "rule")}
KEYS = ("J", "J_noE", "pcc_below_hot", "lw_below_hot", "damage_per_day")


def eval_all(sc):
    sim3.baseline_losses(sc)
    R = {"No BESS": [metrics(sim3.evaluate("none", sc))]}
    for k, dps in pol.items():
        R[k] = [metrics(sim3.evaluate("droop", sc, dp=d)) for d in dps]
    for k, runs in anf.items():
        R[k] = [metrics(eval_anfis(r["sel"], r["mask"], sc=sc)) for r in runs]
    return {k: [{q: float(m[q]) for q in KEYS} for m in v] for k, v in R.items()}


OUTD = dict(levels=LEVELS, zones=[[min(z), max(z)] for z in ZONES], results={})
base = eval_all(TE)
OUTD["results"]["homogeneous"] = base
print("homogeneous", {k: round(np.median([q["J"] for q in v]), 3) for k, v in base.items()}, f"[{time.time()-T0:.0f} s]", flush=True)
TH = np.vstack([r["sel"] for r in anf["ANFIS (R4)"]])
for lev, cfg in LEVELS.items():
    sc = hetero(TE, cfg["sigma"], cfg["lam"], cfg["a"], cfg["b"], cfg["seed"])
    R = eval_all(sc)
    hb = sc["hb"]
    info = dict(mean_factor=float(hb[:, :, 1:].mean()), p99_factor=float(np.percentile(hb[:, :, 1:], 99)),
                max_factor=float(hb.max()))
    # safety layer on these days: false alarms and sign inversions (ten R4 policies, six onsets)
    oo = eval_anfis(TH, sc=sc, esc_on=True, esc=ESC_D, dpf=DPF)
    rr = oo["res"]
    fa = dict(flags=int(rr[:, :, fs.R_NFLAG].sum()), fallbacks=int((rr[:, :, fs.R_TFB] >= 0).sum()),
              trips=int((rr[:, :, fs.R_TTRIP] >= 0).sum()), runs=int(rr.shape[0] * rr.shape[1]))
    o_nf = eval_anfis(TH, sc=sc, rec=True, esc_on=True, esc=ESC_D, dpf=DPF)
    det = n = harm = 0
    for t0 in (180, 540, 720, 900, 1080, 1260):
        of = eval_anfis(TH, sc=sc, rec=True, esc_on=True, esc=ESC_D, dpf=DPF, fault=(4, t0, 30))
        r_ = of["res"]; d_ = (r_[:, :, fs.R_TFB] >= 0) | (r_[:, :, fs.R_TTRIP] >= 0)
        w = slice(t0, min(t0 + 60, 1440))
        extra = (of["V"][:, :, w] < P["Vmin"]).sum(-1) - (o_nf["V"][:, :, w] < P["Vmin"]).sum(-1)
        det += int(d_.sum()); n += d_.size; harm += int((~d_ & (extra > 0)).sum())
    OUTD["results"][lev] = dict(metrics=R, load=info, false_alarm=fa,
                                sign_inversion=dict(detected=det, n=n, rate=det / n, harmful_misses=harm))
    print(lev, {k: round(np.median([q["J"] for q in v]), 3) for k, v in R.items()}, info, fa, round(det / n, 4), harm,
          f"[{time.time()-T0:.0f} s]", flush=True)

# statistics: ANFIS vs droops on each level; change of each policy from the homogeneous days (paired by seed)
ST = {}
for lev in ("homogeneous", "moderate", "strong"):
    R = OUTD["results"][lev] if lev == "homogeneous" else OUTD["results"][lev]["metrics"]
    ja = np.array([q["J"] for q in R["ANFIS (R4)"]]); js = np.array([q["J"] for q in R["Droop (SOC-restoring)"]])
    jt = np.array([q["J"] for q in R["Droop (tuned)"]]); jl = np.array([q["J"] for q in R["Linear x1.84 (R4)"]])
    ST[lev] = dict(median={k: float(np.median([q["J"] for q in v])) for k, v in R.items()},
                   pcc_hot={k: float(np.median([q["pcc_below_hot"] for q in v])) for k, v in R.items()},
                   anfis_vs_soc_p=float(stats.mannwhitneyu(ja, js, method="exact").pvalue),
                   anfis_below_all_tuned=int((ja < jt.min()).sum()),
                   anfis_vs_tuned_p=float(stats.mannwhitneyu(ja, jt, method="exact").pvalue),
                   linc_vs_soc_p=float(stats.mannwhitneyu(jl, js, method="exact").pvalue),
                   soc_below_all_tuned=int((js < jt.min()).sum()), n_soc=int(js.size), n_tuned=int(jt.size), n_anfis=int(ja.size),
                   reduction_vs_nobess={k: float(100 * (1 - np.median([q["J"] for q in v]) / R["No BESS"][0]["J"]))
                                        for k, v in R.items() if k != "No BESS"})
    if lev != "homogeneous":
        H = OUTD["results"]["homogeneous"]
        ST[lev]["delta_vs_homogeneous_median"] = {k: float(np.median([R[k][i]["J"] - H[k][i]["J"] for i in range(len(R[k]))]))
                                                  for k in R}
OUTD["stats"] = ST
json.dump(OUTD, open(os.path.join(OUT, "robustness_r6.json"), "w"), indent=1, default=float)
print(json.dumps(ST, indent=1, default=float)); print("done", round(time.time() - T0), "s")
