"""Rev7 Q3: how the small-signal margin of the trained policies would change if the BESS sat at another bus.

The loop gain is Gamma = -(S_P dP*/dV + S_Q dQ*/dV) (Sec. VI-C), with S_P, S_Q the self-sensitivities of the
voltage at the connection bus. A policy trained at bus 18 keeps its derivatives dP*/dV, dQ*/dV (its input is the
measured voltage), so at bus k its visited gain becomes Gamma_k = -(S_P,k dP*/dV + S_Q,k dQ*/dV). This script
computes S_P,k and S_Q,k by central differences on the exact AC solution (same method as net33.linearize) for every
load bus and three load multipliers, and the largest visited gain of each trained policy family (6k, 40k, 40k with
gain penalty) if it were connected there, from the visited derivatives at the 48 test scenarios (stability_r7.py's
method). Writes results/location_sensitivity.json."""
import json, os
import numpy as np
import net33
from evaluate_r3 import load_runs, eval_anfis, OUT, SPEC, TE
import fastsim2 as fs, sim3
from model2 import P

LIM = 2 / 0.34 - 1
h = 0.05


def sens(bus, mult):
    f = lambda p, q: net33._solve(float(mult), float(p), float(q), net33.P0, net33.Q0, net33.PARENT, net33.ORDER,
                                  net33.RL, net33.XL, float(net33.V_SLACK), int(bus), 1e-12)[0][bus]
    return (f(h, 0) - f(-h, 0)) / (2 * h), (f(0, h) - f(0, -h)) / (2 * h)


S = {m: np.array([sens(b, m) for b in range(1, net33.NB)]) for m in (0.4, 1.0, 1.4)}
sp18, sq18 = S[1.0][net33.PCC - 1]
lin = net33.linearize(1.0)
assert abs(sp18 - lin["dVdP"][net33.PCC]) < 1e-9 and abs(sq18 - lin["dVdQ"][net33.PCC]) < 1e-9


def visited_derivs(theta, mask, o):
    """dP*/dV and dQ*/dV of the raw output (pu of power per pu of voltage) at the visited test states."""
    c, a, b, p = sim3.unpack(SPEC, theta)
    V = o["V"][0]; SOC = o["SOC"][0]; Sn, Tn = V.shape
    Vm = np.concatenate([np.full((Sn, 1), V[:, :1].mean()), V[:, :-1]], 1)
    X = np.stack([SOC, (Vm - 0.9) / 0.2, (TE["f"] - 59.5), (TE["Tamb"] - 20) / 20,
                  np.broadcast_to(((TE["SOH"] - 0.8) / 0.2)[:, None], (Sn, Tn))], -1).reshape(-1, 5)
    for i in range(5):
        if mask[i] == 0:
            X[:, i] = 0.5
    e = 1e-4; Xp, Xm = X.copy(), X.copy(); Xp[:, 1] += e; Xm[:, 1] -= e
    yp = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xp])
    ym = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xm])
    return (yp - ym) / (2 * e) * P["S_max"] / 0.2


out = dict(bus=list(range(2, net33.NB + 1)), limit=LIM,
           S_P={str(m): S[m][:, 0].tolist() for m in S}, S_Q={str(m): S[m][:, 1].tolist() for m in S})
r = S[1.0][:, 0] / sp18
out["ratio_SP_to_bus18"] = r.tolist(); out["ratio_SQ_to_bus18"] = (S[1.0][:, 1] / sq18).tolist()
k_max = int(np.argmax(S[1.0][:, 0] ** 2 + S[1.0][:, 1] ** 2))
print(f"bus 18: S_P {sp18:.4f}, S_Q {sq18:.4f}; largest at bus {k_max + 2}: S_P {S[1.0][k_max, 0]:.4f}, S_Q {S[1.0][k_max, 1]:.4f}")
print("buses with S_P above bus 18:", [b + 2 for b in np.where(S[1.0][:, 0] > sp18 + 1e-12)[0]])
for m in (0.4, 1.4):
    print(f"mult {m}: bus 18 S_P {S[m][net33.PCC - 1, 0]:.4f} S_Q {S[m][net33.PCC - 1, 1]:.4f}")

fam = {}
for tag in ("warmf", "warmf40k", "warmf40kg"):
    rows = []
    for rr in sorted(load_runs(tag, "PSO"), key=lambda q: q["seed"]):
        o = eval_anfis(rr["sel"], rr["mask"], rec=True)
        d = visited_derivs(rr["sel"], rr["mask"], o)
        G = -(S[1.0][:, :1] @ d[:, :1].T + S[1.0][:, 1:] @ d[:, 1:].T)       # (buses, states)
        gmax = G.max(1)
        rows.append(dict(seed=rr["seed"], gmax_bus18=float(gmax[net33.PCC - 1]), gmax_by_bus=gmax.tolist(),
                         n_buses_over_limit=int((gmax > LIM).sum())))
    fam[tag] = rows
    g18 = [q["gmax_bus18"] for q in rows]
    print(tag, "max Gamma at bus 18", [round(x, 2) for x in g18],
          "| seeds over the limit at the weakest bus", sum(q["gmax_by_bus"][k_max] > LIM for q in rows),
          "| over the limit at bus 33", sum(q["gmax_by_bus"][31] > LIM for q in rows))
out["policies"] = fam

# Bus 18 with load-dependent sensitivities: S_P, S_Q at each visited state's load multiplier (interpolated on the exact
# AC solution) instead of the nominal ones at multiplier 1.0 used in the paper.
grid = np.linspace(0.3, 1.8, 31)
SG = np.array([sens(net33.PCC, g) for g in grid])
spt = np.interp(TE["mult"].ravel(), grid, SG[:, 0]); sqt = np.interp(TE["mult"].ravel(), grid, SG[:, 1])
st = {}
for tag in ("warmf", "warmf40k", "warmf40kg"):
    rows = []
    for rr in sorted(load_runs(tag, "PSO"), key=lambda q: q["seed"]):
        d = visited_derivs(rr["sel"], rr["mask"], eval_anfis(rr["sel"], rr["mask"], rec=True))
        Gs = -(spt * d[:, 0] + sqt * d[:, 1])
        rows.append(dict(seed=rr["seed"], gmax=float(Gs.max()), frac_gt_lim=float((Gs > LIM).mean())))
    st[tag] = rows
    print(tag, "load-dependent S: max Gamma", [round(q["gmax"], 2) for q in rows], "seeds over the limit",
          sum(q["frac_gt_lim"] > 0 for q in rows), "max share", round(max(q["frac_gt_lim"] for q in rows), 4))
out["load_dependent_bus18"] = dict(mult_range=[float(TE["mult"].min()), float(TE["mult"].max())], S_grid=SG.tolist(),
                                   grid=grid.tolist(), policies=st)
json.dump(out, open(os.path.join(OUT, "location_sensitivity.json"), "w"), indent=1)
