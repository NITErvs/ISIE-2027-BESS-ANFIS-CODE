"""Small-signal stability of the 1-min voltage-support loop (R4, D43).
Model (fastsim2): the controller reads the PCC voltage of the previous step, its output passes the first-order filter
y_t = y_{t-1} + alpha (u_t - y_{t-1}), and the AC power flow gives the new voltage. For a local gain
G = -(S_p dP/dV + S_q dQ/dV), the linearized loop has the eigenvalues 1 - alpha and 1 - alpha (1 + G), so it is stable
iff -1 < G < 2/alpha - 1. This script measures the onset gain G* on the exact AC feeder (net33.solve) by bisection,
with a linear droop P = -k_P (V - V0), Q = -k_Q (V - V0) whose gains are proportional to (S_p, S_q), for several alpha
and load multipliers. Writes results/stability_onset.json."""
import json, os
import numpy as np
import net33

HERE = os.path.dirname(os.path.abspath(__file__))


def sens(mult):
    lin = net33.linearize(mult)
    return float(lin["V0"][net33.PCC]), float(lin["dVdP"][net33.PCC]), float(lin["dVdQ"][net33.PCC])


def grows(G, alpha, mult, steps=400, d0=1e-4):
    V0, Sp, Sq = sens(mult)
    c = G / (Sp ** 2 + Sq ** 2)
    kP, kQ = c * Sp, c * Sq
    yP, yQ = d0, 0.0                               # small initial perturbation of the injected power
    V = net33.solve(mult, yP, yQ)[0][net33.PCC]
    e0 = abs(V - V0)
    for _ in range(steps):
        uP, uQ = -kP * (V - V0), -kQ * (V - V0)
        yP += alpha * (uP - yP); yQ += alpha * (uQ - yQ)
        V = net33.solve(mult, yP, yQ)[0][net33.PCC]
    return abs(V - V0) > e0


def onset(alpha, mult):
    lo, hi = 0.0, 4.0 / alpha                     # stable at lo, unstable at hi
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if grows(mid, alpha, mult):
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi)


if __name__ == "__main__":
    out = dict(model="G = -(S_p dP/dV + S_q dQ/dV); stable iff -1 < G < 2/alpha - 1", rows=[])
    for mult in (0.4, 0.8, 1.0, 1.2, 1.4):
        V0, Sp, Sq = sens(mult)
        row = dict(mult=mult, V0=V0, Sp=Sp, Sq=Sq, onset={})
        for alpha in (1.0, 0.5, 0.34, 0.2):
            row["onset"][str(alpha)] = dict(measured=onset(alpha, mult), theory=2 / alpha - 1)
        out["rows"].append(row)
        print(mult, round(V0, 4), round(Sp, 4), round(Sq, 4), {a: round(v["measured"], 3) for a, v in row["onset"].items()}, flush=True)
    json.dump(out, open(os.path.join(HERE, "results", "stability_onset.json"), "w"), indent=1)
