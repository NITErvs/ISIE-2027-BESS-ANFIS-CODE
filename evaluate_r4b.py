"""R4 evaluation, part 2: safety layer and stability of the policies trained with the output filter in the loop
(warmf, alpha_out = 0.34). Same procedures as evaluate_r3b.py (D35 plausibility on the requested set-point),
plus the directional check of D41 (pdir), whose threshold vdir is chosen on the training and validation days only:
the largest vdir of the grid that raises no flag in any fault-free training or validation run of the ten policies.
Also: visited-state loop gain G of the trained policies (Section on small-signal stability) and the onset gain of
the 1-min loop on the exact AC feeder (stability_onset). Writes results/summary_r4b.json."""
import json, os, time
import numpy as np
import model2 as m2
from model2 import P
import sim3
import fastsim2 as fs
import net33
from evaluate_r3 import load_runs, median_run, metrics, eval_anfis, TE, OUT, SPEC, S_FIG, ALPHA_OUT

T0 = time.time()
S = {}
runs = load_runs("warmf", "PSO")
assert len(runs) == 10
TH = np.vstack([r["sel"] for r in runs])
tr, va = m2.train_set(), m2.val_set()
for sc in (tr, va, TE):
    sim3.baseline_losses(sc)
s3 = json.load(open(os.path.join(OUT, "summary_r3.json")))
DPF = {"tuned": np.array(s3["baselines"]["Droop (tuned)"]["params"]), "standard": fs.DP_STD}

# ---------------- 1) escalation threshold on the training days (deployed form: with the output filter)
o = eval_anfis(TH, sc=tr)
mx = float(o["res"][:, :, fs.R_MAXDIST].max())
eps = round(max(2.0 * mx, 0.10), 2)
ESC = dict(sim3.ESC, eps=eps)
S["escalation"] = dict(max_training_excess=mx, eps=eps, win=ESC["win"], n1=ESC["n1"], dvs=ESC["dvs"], family="warmf_PSO")
print(f"eps {eps} (max excess {mx:.3f})  [{time.time()-T0:.0f} s]", flush=True)


def fa_count(sc, esc):
    oo = eval_anfis(TH, sc=sc, esc_on=True, esc=esc, dpf=DPF["tuned"])
    rr = oo["res"]
    return dict(flags=int(rr[:, :, fs.R_NFLAG].sum()), runs_flagged=int((rr[:, :, fs.R_NFLAG] > 0).sum()),
                fallbacks=int((rr[:, :, fs.R_TFB] >= 0).sum()), trips=int((rr[:, :, fs.R_TTRIP] >= 0).sum()),
                runs=int(rr.shape[0] * rr.shape[1]))


# ---------------- 2) directional check: threshold from training + validation days only
grid = [0.95, 0.955, 0.96, 0.965, 0.97, 0.975, 0.98]
cal = []
for v in grid:
    e = dict(ESC, pdir=1.0, vdir=v)
    a, b = fa_count(tr, e), fa_count(va, e)
    cal.append(dict(vdir=v, train=a, val=b))
    print(f"vdir {v}: train flags {a['flags']} fb {a['fallbacks']} | val flags {b['flags']} fb {b['fallbacks']}", flush=True)
ok = [c["vdir"] for c in cal if c["train"]["flags"] == 0 and c["val"]["flags"] == 0]
vdir = max(ok) if ok else None
S["directional"] = dict(grid=cal, rule="largest vdir with no flag in any fault-free training or validation run", vdir=vdir)
ESC_D = dict(ESC, pdir=1.0, vdir=vdir) if vdir else dict(ESC)
print(f"vdir chosen {vdir}  [{time.time()-T0:.0f} s]", flush=True)

# ---------------- 3) false alarms on the test days (480 runs), without and with the directional check
S["false_alarm"] = {"without directional check": fa_count(TE, ESC), "with directional check": fa_count(TE, ESC_D)}
S["false_alarm_test_grid"] = []
for v in grid:            # reported for transparency only (the choice above did not use the test days)
    S["false_alarm_test_grid"].append(dict(vdir=v, **fa_count(TE, dict(ESC, pdir=1.0, vdir=v))))
print("false alarms", S["false_alarm"], flush=True)

# ---------------- 4) single-window fault injection on the median-seed policy (noon of the Fig. 2 day)
rep = median_run(runs)
S["representative"] = dict(seed=rep["seed"])
names = {0: "none", 1: "stuck output", 2: "erratic output", 3: "NaN output", 4: "sign inversion", 5: "V-sensor stuck at 1.08 pu"}
cfgs = {"no safety layer": dict(use_filter=False, esc_on=False), "filter only": dict(use_filter=True, esc_on=False),
        "filter + escalation": dict(use_filter=True, esc_on=True)}
t0, ln_ = 720, 30
win = slice(720, 780)
sc1 = {k: (v[S_FIG:S_FIG + 1] if isinstance(v, np.ndarray) else v) for k, v in TE.items()}
for fbk, key in (("tuned", "faults"), ("standard", "faults_std_fallback")):
    S[key] = {}
    for ft in range(6):
        S[key][names[ft]] = {}
        for cn, cf in cfgs.items():
            oo = eval_anfis(rep["sel"], sc=sc1, rec=True, fault=(ft, t0, ln_), esc=ESC_D, dpf=DPF[fbk], **cf)
            rr = oo["res"][0, 0]
            S[key][names[ft]][cn] = dict(
                vmin_window=float(oo["V"][0, 0, win].min()), vmin_day=float(rr[fs.R_VMINPCC]),
                pcc_below_day=float(rr[fs.R_MBPCC]), soc_out_min=float(rr[fs.R_NSOC]),
                t_fallback=float(rr[fs.R_TFB] - t0) if rr[fs.R_TFB] >= 0 else None,
                t_trip=float(rr[fs.R_TTRIP] - t0) if rr[fs.R_TTRIP] >= 0 else None)
print(f"single window done  [{time.time()-T0:.0f} s]", flush=True)

# ---------------- 5) fault grid: 10 policies x 48 scenarios x six onsets, without and with the directional check
ONSETS = [180, 540, 720, 900, 1080, 1260]


def grid_run(esc):
    o_nf = eval_anfis(TH, rec=True, use_filter=True, esc_on=True, esc=esc, dpf=DPF["tuned"])
    G = {}
    for ft in [1, 2, 3, 4, 5]:
        per = []
        for t0g in ONSETS:
            oo = eval_anfis(TH, rec=True, use_filter=True, esc_on=True, esc=esc, dpf=DPF["tuned"], fault=(ft, t0g, 30))
            r_ = oo["res"]; tfb = r_[:, :, fs.R_TFB]; ttr = r_[:, :, fs.R_TTRIP]
            det = np.where(tfb >= 0, tfb, np.where(ttr >= 0, ttr, np.nan)) - t0g
            und = np.isnan(det)
            wg = slice(t0g, min(t0g + 60, 1440))
            extra = (oo["V"][:, :, wg] < P["Vmin"]).sum(-1) - (o_nf["V"][:, :, wg] < P["Vmin"]).sum(-1)
            per.append(dict(onset_h=t0g // 60, n=int(det.size), detected=int((~und).sum()),
                            early=int(((tfb >= 0) & (tfb < t0g)).sum()),
                            delay_min=float(np.nanmin(det)) if (~und).any() else None,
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
                            undetected=tot - dt_, undetected_harmful=sum(p_["undetected_harmful"] for p_ in per),
                            undetected_extra_min_max=max(p_["undetected_extra_min_max"] for p_ in per))
    return dict(false_fallbacks_nofault=int((o_nf["res"][:, :, fs.R_TFB] >= 0).sum()), faults=G)


S["fault_grid"] = {"without directional check": grid_run(ESC), "with directional check": grid_run(ESC_D)}
S["fault_grid_meta"] = dict(onsets_h=[t // 60 for t in ONSETS], duration_min=30, policies=len(runs), scenarios=int(TE["mult"].shape[0]))
for k, g in S["fault_grid"].items():
    print(k, {f: (round(v["rate"], 4), v["delay_min"], v["delay_max"], v["undetected_harmful"]) for f, v in g["faults"].items()}, flush=True)

# ---------------- 6) visited-state loop gain of the trained policies (unfiltered output, test days)
# G = -(S_p dP*/dV + S_q dQ*/dV); the 1-min loop with the first-order filter alpha is stable iff -1 < G < 2/alpha - 1
Sp, Sq = None, None
lin = net33.linearize(1.0)
Sp, Sq = float(lin["dVdP"][net33.PCC]), float(lin["dVdQ"][net33.PCC])


def visited_gain(theta, mask, o_rec):
    c, a, b, p = sim3.unpack(SPEC, theta)
    V = o_rec["V"][0]; SOC = o_rec["SOC"][0]
    Sn, Tn = V.shape
    Vm = np.concatenate([np.full((Sn, 1), V[:, :1].mean()), V[:, :-1]], 1)   # measured = previous step
    X = np.stack([SOC, (Vm - 0.9) / 0.2, (TE["f"] - 59.5), (TE["Tamb"] - 20) / 20,
                  np.broadcast_to(((TE["SOH"] - 0.8) / 0.2)[:, None], (Sn, Tn))], -1).reshape(-1, 5)
    for i in range(5):
        if mask[i] == 0:
            X[:, i] = 0.5
    h = 1e-4
    Xp, Xm = X.copy(), X.copy(); Xp[:, 1] += h; Xm[:, 1] -= h
    yp = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xp])
    ym = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xm])
    dy = (yp - ym) / (2 * h) * P["S_max"] / 0.2          # d(P*,Q*)/dV in pu per pu
    return -(Sp * dy[:, 0] + Sq * dy[:, 1])


S["stability"] = dict(Sp=Sp, Sq=Sq, limit_unfiltered=1.0, limit_filtered=2 / ALPHA_OUT - 1, per_family={})
for tag in ("warmf", "warm"):
    rr_ = load_runs(tag, "PSO")
    per = []
    for r in rr_:
        orec = eval_anfis(r["sel"], r["mask"], rec=True)
        G = visited_gain(r["sel"], r["mask"], orec)
        per.append(dict(seed=r["seed"], max=float(G.max()), p99=float(np.percentile(G, 99)), median=float(np.median(G)),
                        frac_gt1=float((G > 1).mean()), frac_gt_lim=float((G > 2 / ALPHA_OUT - 1).mean()),
                        min=float(G.min())))
    S["stability"]["per_family"][tag] = per
    print(tag, "G max per seed", [round(q["max"], 2) for q in per], "frac>1", [round(q["frac_gt1"], 3) for q in per], flush=True)

json.dump(S, open(os.path.join(OUT, "summary_r4b.json"), "w"), indent=1, default=float)
print("done", round(time.time() - T0), "s", flush=True)
