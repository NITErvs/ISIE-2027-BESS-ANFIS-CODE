"""Python front end of the compiled R2 simulator (fastsim2 + net33)."""
import numpy as np
import model2 as m2
from model2 import P
import fastsim2 as fs
import net33 as nw

COST_REF = 50.0                            # USD/day
W = dict(V=20.0, d=1.0, f=1.0, E=100.0)   # voltage first
ESC = dict(eps=0.70, win=15, n1=10, dvs=0.03)   # eps recalibrated after training (evaluate)

_DUMMY3 = np.zeros((1, 1, 5))
_DUMMYP = np.zeros((1, 2, 1, 6))
_DUMMYS = np.zeros((1, 1))
CTRL = {"none": 0, "droop": 1, "anfis": 2, "schedule": 3}


def unpack(spec, theta):
    c, a, b, p = spec.unpack(np.atleast_2d(theta))
    return (np.ascontiguousarray(c), np.ascontiguousarray(a),
            np.ascontiguousarray(b), np.ascontiguousarray(p))


_NOHB = np.ones((1, 1, 1))   # no per-bus heterogeneity (default; v1.3.0 robustness test passes sc['hb'])
_NOQR = np.ones((1, 1))      # no reactive-load factor (default; v1.5.2 measured-load test passes sc['qr'])


def _run(ct, sc, c, a, b, p, mask, dp, dpf, schP, schQ, prm, use_filter, esc_on, fault, rec):
    M = c.shape[0] if ct == 2 else 1
    S_, T = sc["mult"].shape
    res = np.zeros((M, S_, fs.NRES))
    if rec:
        rec_arr = [np.zeros((M, S_, T)) for _ in range(6)]
    else:
        rec_arr = [np.zeros((1, 1, 1)) for _ in range(6)]
    fs.run(ct, c, a, b, p, mask, dp, dpf, schP, schQ,
           np.ascontiguousarray(sc["mult"]), np.ascontiguousarray(sc.get("hb", _NOHB), dtype=float),
           np.ascontiguousarray(sc.get("qr", _NOQR), dtype=float),
           np.ascontiguousarray(sc["Tamb"]),
           np.ascontiguousarray(sc["f"]), np.ascontiguousarray(sc["SOH"], dtype=float),
           nw.P0, nw.Q0, nw.LW, nw.PARENT, nw.ORDER, nw.RL, nw.XL, nw.PCC, prm,
           bool(use_filter), bool(esc_on), int(fault[0]), int(fault[1]), int(fault[2]),
           bool(rec), res, *rec_arr)
    return res, rec_arr


def baseline_losses(sc, prm=None):
    """Feeder losses without BESS (pu*h per scenario), cached in sc['loss0']."""
    if "loss0" not in sc:
        prm = fs.make_prm(P, ESC) if prm is None else prm
        res, _ = _run(0, sc, _DUMMY3, _DUMMY3, _DUMMY3, _DUMMYP, np.ones(5), fs.DP_STD, fs.DP_STD,
                      _DUMMYS, _DUMMYS, prm, True, False, (0, 0, 0), False)
        sc["loss0"] = res[0, :, fs.R_LOSSF].copy()
    return sc["loss0"]


def evaluate(ctrl, sc, spec=None, theta=None, dp=None, sched=None, cost_mode="tlw_mrl",
             mask=None, use_filter=True, esc_on=False, fault=(0, 0, 0), rec=False, esc=None,
             prm=None, dpf=None):
    """ctrl: 'none' | 'droop' | 'anfis' | 'schedule'. Returns dict of (M, S) arrays.
    dp: droop parameters (fs.DP_STD if None); sched: (P*, Q*) arrays of shape (S, T)."""
    ct = CTRL[ctrl]
    if ct == 2:
        c, a, b, p = unpack(spec, theta)
    else:
        c = a = b = _DUMMY3; p = _DUMMYP
    M = c.shape[0] if ct == 2 else 1
    mask = np.ones(5) if mask is None else np.asarray(mask, float)
    prm = fs.make_prm(P, esc or ESC) if prm is None else prm
    dp = fs.DP_STD if dp is None else np.asarray(dp, float)
    dpf = fs.DP_STD if dpf is None else np.asarray(dpf, float)
    if ct == 3:
        schP = np.ascontiguousarray(sched[0], dtype=float); schQ = np.ascontiguousarray(sched[1], dtype=float)
    else:
        schP = schQ = _DUMMYS
    loss0 = baseline_losses(sc, prm)
    res, ra = _run(ct, sc, c, a, b, p, mask, dp, dpf, schP, schQ, prm, use_filter, esc_on, fault, rec)
    S_ = sc["mult"].shape[0]
    SOHm = np.broadcast_to(sc["SOH"], (M, S_))
    delta = res[:, :, fs.R_DELTA]
    cost = m2.degradation_cost(delta, SOHm, cost_mode)
    closs = P["price_loss"] * (res[:, :, fs.R_LOSSF] - loss0[None, :] + res[:, :, fs.R_LOSSI])
    JV = res[:, :, fs.R_JV]
    Jd = (cost + closs) / COST_REF
    Jf = res[:, :, fs.R_FD]
    JE = (res[:, :, fs.R_SOCT] - P["SOC0"]) ** 2
    J = W["V"] * JV + W["d"] * Jd + W["f"] * Jf + W["E"] * JE
    if prm[fs.I_GCAP] > 0.0:                     # R7: training-only penalty on the loop gain above its cap
        J = J + prm[fs.I_WG] * res[:, :, fs.R_GPEN]
    out = dict(J=J, JV=JV, Jd=Jd, Jf=Jf, JE=JE, cost=cost, closs=closs, delta=delta, res=res)
    if rec:
        out.update(V=ra[0], Vf=ra[1], Pb=ra[2], Qb=ra[3], SOC=ra[4], mode=ra[5])
    return out


def fitness_fn(spec, sc, cost_mode="tlw_mrl", mask=None, alpha_out=1.0, gain_cap=0.0, w_gain=0.0):
    """alpha_out < 1 puts the D34 output filter inside the loop (R4); 1 = v1.1.0 training.
    R7: gain_cap > 0 adds w_gain * mean_t max(0, G_t - gain_cap)^2, G_t = -(S_P dP*/dV + S_Q dQ*/dV) at the visited
    state with the base-load sensitivities of the PCC (the quantity bounded by the small-signal condition)."""
    baseline_losses(sc)
    esc = None if alpha_out == 1.0 else dict(ESC, alpha_out=alpha_out)
    if gain_cap > 0.0:
        lin = nw.linearize(1.0)
        esc = dict(esc or ESC, gain_cap=gain_cap, w_gain=w_gain,
                   gain_sp=float(lin["dVdP"][nw.PCC]), gain_sq=float(lin["dVdQ"][nw.PCC]))
    def fit(theta):
        return evaluate("anfis", sc, spec, theta, cost_mode=cost_mode, mask=mask, esc=esc)["J"].mean(axis=1)
    return fit


def droop_fitness_fn(sc, cost_mode="tlw_mrl"):
    """Fitness of a population of droop parameter vectors (rows), evaluated one by one."""
    baseline_losses(sc)
    def fit(D):
        D = np.atleast_2d(D)
        return np.array([evaluate("droop", sc, dp=d, cost_mode=cost_mode)["J"].mean() for d in D])
    return fit
