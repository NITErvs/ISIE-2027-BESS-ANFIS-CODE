"""Rev7 R1-W2: the trained policies under two measured load shapes, without retraining (evaluation only).

Data: typical hot-day profiles (averages of hot days, 15-min resolution) of two 13.2 kV feeders of a Panamanian
distributor, anonymized and stored as shapes only (data/load_shape_*.csv: active power in per unit of the daily peak,
and the ratio Q/P): 'residential' (rural/suburban, evening peak) and 'commercial' (urban commercial and industrial,
midday peak).

Scenarios: the 24 hot test days (their ambient temperature, frequency and SOH), with the load multiplier replaced by
the measured shape, linearly interpolated to 1 min and scaled to one of three levels set by the synthetic hot test
days: 'energy' (same median daily energy, a mild case), 'severity' (same mean cost without BESS, 236.1, found by
bisection; the main case) and 'peak' (same median daily peak, a stress case: the measured shapes keep a high load
all day, so the feeder stays below the limit for most of it). Variants at the 'severity' level:
  'rough'  the moderate branch-level AR(1) deviations and spikes of Sec. VIII-E on top (the averaged profiles are
           smoother than single days);
  'pf'     the measured power factor: the reactive loads are multiplied by (Q/P)(t) / (sum Q0 / sum P0).
Policies: SOC-restoring droop (6 000 evaluations, seeds 1-10), ANFIS with 6 000 evaluations (warmf), 40 000
(warmf40k) and 40 000 with the gain penalty (warmf40kg), and no BESS. Metrics: J, minutes per day below the limit at
the PCC, damage per day; at the 'severity' level, the largest visited loop gain (nominal sensitivities, Sec. VI-C).
Also tests why the ANFIS falls behind on the residential shape: the same 'severity' scenarios with the ambient
temperature of each day shifted (circularly) so that its peak meets the evening load peak (python measured_loads.py
--tamb runs only this part). Writes results/measured_loads.json and results/measured_loads_tamb_shift.json."""
import csv, glob, json, os
import numpy as np
from scipy import stats
import sim3, fastsim2 as fs
import net33
from model2 import P
from evaluate_r3 import load_runs, eval_anfis, metrics, TE, OUT, SPEC
from hetero_r5 import LEVELS, hetero

HERE = os.path.dirname(os.path.abspath(__file__))
LIM = 2 / 0.34 - 1
HOT = np.where(TE["hot"].astype(bool))[0]
PEAK_REF = float(np.median(TE["mult"][HOT].max(1)))
MEAN_REF = float(np.median(TE["mult"][HOT].mean(1)))


def shape(name):
    rows = list(csv.DictReader(open(os.path.join(HERE, "data", f"load_shape_{name}.csv"))))
    p = np.array([float(r["p_pu_of_peak"]) for r in rows]); qp = np.array([float(r["q_over_p"]) for r in rows])
    t = np.arange(1440.0); tk = np.arange(97) * 15.0
    return np.interp(t, tk, np.r_[p, p[0]]), np.interp(t, tk, np.r_[qp, qp[0]])


def scenarios(name, L, variant="plain"):
    p, qp = shape(name)
    p = p / p.max()                      # interpolation keeps the peak, but be exact
    sc = {k: (v[HOT].copy() if isinstance(v, np.ndarray) and v.shape[:1] == (48,) else v) for k, v in TE.items() if k != "loss0"}
    sc["mult"] = np.tile(L * PEAK_REF * p, (len(HOT), 1))
    sc["hot"] = np.ones(len(HOT), dtype=TE["hot"].dtype)
    if variant == "rough":
        c = LEVELS["moderate"]; sc = hetero(sc, c["sigma"], c["lam"], c["a"], c["b"], c["seed"] + 100)
    elif variant == "pf":
        sc["qr"] = np.tile(qp / (net33.Q0.sum() / net33.P0.sum()), (len(HOT), 1))
    sim3.baseline_losses(sc)
    return sc


def droop_runs(tag):
    out = []
    for f in sorted(glob.glob(os.path.join(OUT, f"{tag}_s*.npz"))):
        s = int(f.rsplit("_s", 1)[1].split(".")[0]); d = np.load(f)
        out.append(dict(seed=s, sel=d["sel"]))
    return sorted(out, key=lambda r: r["seed"])


def visited_gain(theta, mask, o, sc):
    """Largest loop gain Gamma at the visited states (nominal PCC sensitivities, Sec. VI-C)."""
    lin = net33.linearize(1.0); sp, sq = lin["dVdP"][net33.PCC], lin["dVdQ"][net33.PCC]
    c, a, b, p = sim3.unpack(SPEC, theta)
    V = o["V"][0]; SOC = o["SOC"][0]; Sn, Tn = V.shape
    Vm = np.concatenate([np.full((Sn, 1), V[:, :1].mean()), V[:, :-1]], 1)
    X = np.stack([SOC, (Vm - 0.9) / 0.2, (sc["f"] - 59.5), (sc["Tamb"] - 20) / 20,
                  np.broadcast_to(((sc["SOH"] - 0.8) / 0.2)[:, None], (Sn, Tn))], -1).reshape(-1, 5)
    for i in range(5):
        if mask[i] == 0:
            X[:, i] = 0.5
    e = 1e-4; Xp, Xm = X.copy(), X.copy(); Xp[:, 1] += e; Xm[:, 1] -= e
    yp = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xp])
    ym = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xm])
    d = (yp - ym) / (2 * e) * P["S_max"] / 0.2
    G = -(sp * d[:, 0] + sq * d[:, 1])
    return float(G.max()), float((G > LIM).mean())


FAM = {"SOC droop": ("droop", "droopsoc"), "ANFIS 6k": ("anfis", "warmf"), "ANFIS 40k": ("anfis", "warmf40k"),
       "ANFIS 40k, gain penalty": ("anfis", "warmf40kg")}
POL = {lab: (droop_runs(tag) if kind == "droop" else sorted(load_runs(tag, "PSO"), key=lambda r: r["seed"]))
       for lab, (kind, tag) in FAM.items()}
assert all(len(v) == 10 for v in POL.values()), {k: len(v) for k, v in POL.items()}
KEYS = ("J", "pcc_below_hot", "damage_per_day", "JV", "Jd", "JE")


def evaluate_set(sc, gains=False):
    out = {"No BESS": {k: metrics(sim3.evaluate("none", sc), sc=sc)[k] for k in KEYS}}
    for lab, (kind, _) in FAM.items():
        rows = []
        for r in POL[lab]:
            if kind == "droop":
                o = sim3.evaluate("droop", sc, dp=r["sel"])
            else:
                o = eval_anfis(r["sel"], r["mask"], sc=sc, rec=gains)
            m = metrics(o, sc=sc); row = {k: m[k] for k in KEYS}; row["seed"] = r["seed"]
            if gains and kind == "anfis":
                row["gain_max"], row["frac_gt_lim"] = visited_gain(r["sel"], r["mask"], o, sc)
            rows.append(row)
        out[lab] = rows
    return out


def mw(a, b):
    return float(stats.mannwhitneyu(a, b, method="exact").pvalue)


def summary(res):
    J = lambda lab: np.array([q["J"] for q in res[lab]])
    s = {"No BESS": res["No BESS"]}
    for lab in FAM:
        s[lab] = {k: float(np.median([q[k] for q in res[lab]])) for k in res[lab][0] if k != "seed"}
    d = J("SOC droop")
    for lab in ("ANFIS 6k", "ANFIS 40k", "ANFIS 40k, gain penalty"):
        a = J(lab)
        s[lab]["p_vs_droop"] = mw(a, d); s[lab]["n_below_all_droop"] = int((a < d.min()).sum())
        s[lab]["n_above_all_droop"] = int((a > d.max()).sum())
    g, u = J("ANFIS 40k, gain penalty"), J("ANFIS 40k")
    s["gain penalty vs unpenalized (paired)"] = float(stats.wilcoxon(g, u).pvalue)
    return s


def nobess_J(sc):
    return metrics(sim3.evaluate("none", sc), sc=sc)["J"]


def levels(name):
    """Scale factors L (peak = L * PEAK_REF) for the three levels of one shape."""
    p, _ = shape(name)
    J_ref = nobess_J(scenarios_te_hot())
    lo, hi = 0.3, 1.0
    assert nobess_J(scenarios(name, lo)) < J_ref < nobess_J(scenarios(name, hi))
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if nobess_J(scenarios(name, mid)) < J_ref else (lo, mid)
    return dict(energy=MEAN_REF / (p.mean() * PEAK_REF), severity=0.5 * (lo + hi), peak=1.0), J_ref


def scenarios_te_hot():
    sc = {k: (v[HOT].copy() if isinstance(v, np.ndarray) and v.shape[:1] == (48,) else v) for k, v in TE.items() if k != "loss0"}
    sim3.baseline_losses(sc)
    return sc


def tamb_shift():
    L = json.load(open(os.path.join(OUT, "measured_loads.json")))["levels"]["residential"]["severity"]
    p, _ = shape("residential")
    sc = scenarios("residential", L)
    sh = int(round(p.argmax() - np.median(TE["Tamb"][HOT].argmax(1))))
    sc["Tamb"] = np.roll(sc["Tamb"], sh, axis=1)
    res = evaluate_set(sc); sm = summary(res)
    print("residential severity, ambient temperature shifted by", sh, "min |",
          "; ".join(f"{lab}: {sm[lab]['J']:.2f}" + (f" p={sm[lab]['p_vs_droop']:.3f}" if "p_vs_droop" in sm[lab] else "") for lab in FAM))
    json.dump(dict(shift_min=sh, per_policy=res, summary=sm), open(os.path.join(OUT, "measured_loads_tamb_shift.json"), "w"), indent=1)


if __name__ == "__main__" and "--tamb" in __import__("sys").argv:
    tamb_shift()
elif __name__ == "__main__":
    print(f"reference peak multiplier {PEAK_REF:.4f}, daily mean {MEAN_REF:.4f} (medians of the {len(HOT)} hot test days)")
    R = dict(peak_ref=PEAK_REF, mean_ref=MEAN_REF, levels={}, sets={})
    R["hot_day_peak_hour"] = dict(load=float(np.median(TE["mult"][HOT].argmax(1)) / 60), tamb=float(np.median(TE["Tamb"][HOT].argmax(1)) / 60),
                                  **{nm: float(shape(nm)[0].argmax() / 60) for nm in ("residential", "commercial")})
    res_te = evaluate_set(scenarios_te_hot())
    R["sets"]["synthetic hot days"] = dict(per_policy=res_te, summary=summary(res_te))
    print("synthetic hot days | no BESS J", round(res_te["No BESS"]["J"], 1), "|",
          "; ".join(f"{lab}: {R['sets']['synthetic hot days']['summary'][lab]['J']:.2f}" for lab in FAM), flush=True)
    for name in ("residential", "commercial"):
        Ls, J_ref = levels(name); R["levels"][name] = Ls; R["J_ref_no_bess"] = J_ref
        print(name, {k: round(v, 4) for k, v in Ls.items()}, "peak multipliers", {k: round(v * PEAK_REF, 3) for k, v in Ls.items()}, flush=True)
        for lev in ("energy", "severity", "peak"):
            for var in (("plain", "rough", "pf") if lev == "severity" else ("plain",)):
                key = f"{name} {lev} {var}"
                res = evaluate_set(scenarios(name, Ls[lev], var), gains=(lev == "severity" and var == "plain"))
                sm = summary(res)
                R["sets"][key] = dict(per_policy=res, summary=sm)
                print(key, "| no BESS J", round(sm["No BESS"]["J"], 1), "min", round(sm["No BESS"]["pcc_below_hot"]),
                      "|", "; ".join(f"{lab}: {sm[lab]['J']:.2f}" + (f" p={sm[lab]['p_vs_droop']:.3f}" if "p_vs_droop" in sm[lab] else "")
                                     for lab in FAM), "| pen vs unpen p", round(sm["gain penalty vs unpenalized (paired)"], 3), flush=True)
                if lev == "severity" and var == "plain":
                    for lab in ("ANFIS 6k", "ANFIS 40k", "ANFIS 40k, gain penalty"):
                        gm = [q["gain_max"] for q in res[lab]]
                        print("   ", lab, "max Gamma", round(min(gm), 2), "-", round(max(gm), 2), "seeds over",
                              sum(q["frac_gt_lim"] > 0 for q in res[lab]), flush=True)
                json.dump(R, open(os.path.join(OUT, "measured_loads.json"), "w"), indent=1)
    tamb_shift()
