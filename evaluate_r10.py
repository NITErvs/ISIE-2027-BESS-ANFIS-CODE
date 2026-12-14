"""Rev8 R1-W1/Q1: input ablation. The ANFIS trained without the ambient-temperature input (mask 11101; tags warmfnoT,
6 000 evaluations, and warmfnoT40k, 40 000), against the SOC-restoring droop and against the five-input ANFIS of the
same budget, seed by seed (same seeds and swarms; only the input set differs).

Evaluates on the 48 synthetic test scenarios (Table II metrics, oracle share), on the measured load shapes of
measured_loads.py (all ten sets) and records the largest visited loop gain on the synthetic test days and on the
residential shape. Writes results/summary_r10_notamb.json."""
import json, os
import numpy as np
from scipy import stats
import sim3
import measured_loads as ml
from evaluate_r3 import load_runs, eval_anfis, metrics, TE, OUT

NEW = {"ANFIS 6k, no temperature": "warmfnoT", "ANFIS 40k, no temperature": "warmfnoT40k"}
PAIR = {"ANFIS 6k, no temperature": "ANFIS 6k", "ANFIS 40k, no temperature": "ANFIS 40k"}
POLN = {lab: sorted(load_runs(tag, "PSO"), key=lambda r: r["seed"]) for lab, tag in NEW.items()}
for lab, rs in POLN.items():
    assert all(int(r["mask"][3]) == 0 and int(r["mask"].sum()) == 4 for r in rs), lab
    print(lab, "seeds", [r["seed"] for r in rs])
M7 = json.load(open(os.path.join(OUT, "measured_loads.json")))
R7 = json.load(open(os.path.join(OUT, "summary_r7_budget.json")))["families"]
S3B = json.load(open(os.path.join(OUT, "summary_r3.json")))["baselines"]
J0, JO = S3B["No BESS"]["J"], S3B["MPC oracle"]["J"]
share = lambda J: 100 * (J0 - J) / (J0 - JO)


def mw(a, b):
    return float(stats.mannwhitneyu(a, b, method="exact").pvalue)


def wx(a, b):
    return float(stats.wilcoxon(a, b).pvalue) if len(a) >= 5 else float("nan")


def eval_family(rs, sc, gains=False):
    rows = []
    for r in rs:
        o = eval_anfis(r["sel"], r["mask"], sc=sc, rec=gains)
        m = metrics(o, sc=sc); row = {k: m[k] for k in ml.KEYS}; row["seed"] = r["seed"]
        if gains:
            row["gain_max"], row["frac_gt_lim"] = ml.visited_gain(r["sel"], r["mask"], o, sc)
        rows.append(row)
    return rows


out = dict(families=list(NEW), sets={})
# --- synthetic test set (48 scenarios), as Table II
syn = {}
for lab, rs in POLN.items():
    rows = eval_family(rs, TE, gains=True)
    syn[lab] = dict(per_seed=rows, median={k: float(np.median([q[k] for q in rows])) for k in rows[0] if k != "seed"})
out["synthetic_test"] = syn

# --- measured shapes (same scenarios and policies as measured_loads.py) and the synthetic hot days
for key, v in M7["sets"].items():
    if key == "synthetic hot days":
        sc = ml.scenarios_te_hot()
    else:
        name, lev, var = key.split(" ")
        sc = ml.scenarios(name, M7["levels"][name][lev], var)
    gains = key == "residential severity plain"
    S = {}
    d = np.array([q["J"] for q in v["per_policy"]["SOC droop"]])
    for lab, rs in POLN.items():
        rows = eval_family(rs, sc, gains=gains)
        a = np.array([q["J"] for q in rows])
        base = {q["seed"]: q["J"] for q in v["per_policy"][PAIR[lab]]}
        b = np.array([base[q["seed"]] for q in rows])
        S[lab] = dict(per_seed=rows, J=float(np.median(a)), p_vs_droop=mw(a, d), better_than_droop=bool(np.median(a) < np.median(d)),
                      J_with_temperature=float(np.median(b)), p_vs_with_temperature=wx(a, b), n_lower_than_with_temperature=int((a < b).sum()))
        if gains:
            S[lab]["gain_max"] = float(max(q["gain_max"] for q in rows)); S[lab]["n_over_limit"] = int(sum(q["frac_gt_lim"] > 0 for q in rows))
    S["SOC droop J"] = float(np.median(d))
    out["sets"][key] = S
    print(f"{key:32s} droop {np.median(d):7.2f} | " + " | ".join(
        f"{lab.split(',')[0]} noT {S[lab]['J']:.2f} (p_droop={S[lab]['p_vs_droop']:.3f}; with T {S[lab]['J_with_temperature']:.2f}, p={S[lab]['p_vs_with_temperature']:.3f})"
        for lab in NEW) + (f" | gains noT40k max {S['ANFIS 40k, no temperature']['gain_max']:.2f}, over {S['ANFIS 40k, no temperature']['n_over_limit']}" if gains else ""), flush=True)

# --- synthetic test (48 scenarios): against the SOC-restoring droop and the five-input ANFIS of the same budget
dsoc = np.array([q["J"] for q in R7["SOC droop 6k"]["per_seed"]])
for lab, ref in (("ANFIS 6k, no temperature", "ANFIS 6k"), ("ANFIS 40k, no temperature", "ANFIS 40k")):
    a = np.array([q["J"] for q in syn[lab]["per_seed"]]); seeds = [q["seed"] for q in syn[lab]["per_seed"]]
    bref = {q["seed"]: q["J"] for q in R7[ref]["per_seed"]}; b = np.array([bref[s] for s in seeds])
    syn[lab].update(share=share(float(np.median(a))), p_vs_droop=mw(a, dsoc), J_with_temperature=float(np.median(b)),
                    p_vs_with_temperature=wx(a, b), n_lower_than_with_temperature=int((a < b).sum()),
                    n_over_limit=int(sum(q["frac_gt_lim"] > 0 for q in syn[lab]["per_seed"])),
                    gain_max=float(max(q["gain_max"] for q in syn[lab]["per_seed"])))
for lab in NEW:
    print(lab, "synthetic test (48 scenarios) median",
          {k: round(v, 3) for k, v in syn[lab]["median"].items() if k in ("J", "pcc_below_hot", "gain_max", "frac_gt_lim")},
          "seeds over limit", sum(q["frac_gt_lim"] > 0 for q in syn[lab]["per_seed"]))
json.dump(out, open(os.path.join(OUT, "summary_r10_notamb.json"), "w"), indent=1)
