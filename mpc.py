"""
MPC comparators of the R2 study (Paros): oracle MPC (perfect forecast of the whole day)
and receding-horizon MPC (climatological forecast). Both minimise the same daily cost J
as the ANFIS and are evaluated by replaying their set-points in the compiled simulator
(sim3.evaluate("schedule", ...)).

Formulation (knots tau_0 < ... < tau_K = T-1, gaps g_k = tau_{k+1}-tau_k, g_K = 1; the
1-min program is the linear interpolation of the knot values; at resolution n = 1 every
minute is a knot and the model is exact in time):
  variables  Pd, Pc >= 0 (P = Pd - Pc), Q, s >= ||(P, Q)||, p_inv, SOC_k, slacks v
  SOC_{k+1} = SOC_k - dt/(SOH E)[a_k e_k + b_k e_{k+1}],  e = Pd/eta_d - eta_c Pc,
              a_k = (g_k+1)/2, b_k = (g_k-1)/2   (exact sum of the interpolated minutes)
  SOC_min + m <= SOC_k <= SOC_max - m
  P_k <= S SOH, P_k <= S SOH (SOC_k - SOC_min - m)/0.05            (filter taper, discharge)
 -P_k <= S SOH, -P_k <= S SOH (SOC_max - m - SOC_k)/0.05            (filter taper, charge)
  s_k <= S, |P_0 - P_prev| <= rho_P S, |P_{k+1} - P_k| <= g_k rho_P S (same for Q, rho_Q)
  p_inv >= l1 s + l2 s^2 / S
  network (per knot, linearised around (P_ref, Q_ref) at the knot multiplier):
  V_kb ~ Vc_kb + dVdP_kb (P_k - p_inv_k - P_ref_k) + dVdQ_kb (Q_k - Q_ref_k)
  dL_k ~ (Lc_k - L0_k) + Lp dP + Lq dQ + 1/2 [dP dQ] H+ [dP dQ]^T   (H+ = PSD projection)
  J = W_V sum w_k LW_b (v_kb/0.01)^2/60 + W_d [pi dt sum w_k (dL_k + p_inv_k)
      + c_thr dt sum w_k (Pd_k + Pc_k)]/COST_REF + W_E (SOC_K' - SOC0)^2
  with w_k the number of minutes carried by knot k, c_thr = C_net w(x)/(N_f(d_ref) 2 d_ref SOH E).
"""
import time
import numpy as np
import scipy.sparse as sp
import cvxpy as cp
import model2 as m2
from model2 import P
import net33 as nw
import fastsim2 as fs
import sim3

S = P["S_max"]; DT = P["dt_h"]; T = P["T"]; TAPER = 0.05
NB = nw.NB
VSC = 0.01
UV_BAND = 0.06              # undervoltage slacks only where V without BESS < Vmin + 0.06


# ------------------------------------------------------------------ network model
_GRID = {}
_LKEYS = ("V0", "dVdP", "dVdQ", "L0", "Lp", "Lq", "Lpp", "Lqq", "Lpq")


def grid():
    """Linearisation around zero injection tabulated in the load multiplier."""
    if not _GRID:
        ms = np.round(np.arange(0.30, 1.70 + 1e-9, 0.005), 6)
        L = [nw.linearize(m) for m in ms]
        _GRID["m"] = ms
        for k in _LKEYS:
            _GRID[k] = np.array([l[k] for l in L])
    return _GRID


def lin_zero(mults):
    g = grid()
    m = np.clip(np.asarray(mults, float), g["m"][0], g["m"][-1])
    x = (m - g["m"][0]) / 0.005
    i = np.minimum(np.floor(x).astype(int), g["m"].size - 2)
    f = (x - i)
    out = {}
    for k in _LKEYS:
        A = g[k]
        ff = f[:, None] if A.ndim == 2 else f
        out[k] = (1 - ff) * A[i] + ff * A[i + 1]
    K = m.size
    out.update(Vc=out["V0"].copy(), Lc=out["L0"].copy(), Pref=np.zeros(K), Qref=np.zeros(K),
               pinv_ref=np.zeros(K))
    return out


def lin_around(mults, Pnet_ref, Q_ref, pinv_ref, h=0.05):
    """Re-linearisation (SCP) around the previous solution, by central differences of
    the exact AC solution at each knot (9 power flows per knot)."""
    base = lin_zero(mults)
    K = len(mults)
    Vc = np.empty((K, NB)); dVdP = np.empty((K, NB)); dVdQ = np.empty((K, NB))
    Lc = np.empty(K); Lp = np.empty(K); Lq = np.empty(K)
    Lpp = np.empty(K); Lqq = np.empty(K); Lpq = np.empty(K)
    for k in range(K):
        m = float(mults[k]); p0 = float(Pnet_ref[k]); q0 = float(Q_ref[k])
        F = {(i, j): nw.solve(m, p0 + i * h, q0 + j * h)[:2] for i in (-1, 0, 1) for j in (-1, 0, 1)}
        Vc[k], Lc[k] = F[(0, 0)]
        dVdP[k] = (F[(1, 0)][0] - F[(-1, 0)][0]) / (2 * h)
        dVdQ[k] = (F[(0, 1)][0] - F[(0, -1)][0]) / (2 * h)
        Lp[k] = (F[(1, 0)][1] - F[(-1, 0)][1]) / (2 * h)
        Lq[k] = (F[(0, 1)][1] - F[(0, -1)][1]) / (2 * h)
        Lpp[k] = (F[(1, 0)][1] - 2 * Lc[k] + F[(-1, 0)][1]) / h ** 2
        Lqq[k] = (F[(0, 1)][1] - 2 * Lc[k] + F[(0, -1)][1]) / h ** 2
        Lpq[k] = (F[(1, 1)][1] - F[(1, -1)][1] - F[(-1, 1)][1] + F[(-1, -1)][1]) / (4 * h * h)
    base.update(Vc=Vc, dVdP=dVdP, dVdQ=dVdQ, Lc=Lc, Lp=Lp, Lq=Lq, Lpp=Lpp, Lqq=Lqq, Lpq=Lpq,
                Pref=np.asarray(Pnet_ref, float), Qref=np.asarray(Q_ref, float),
                pinv_ref=np.asarray(pinv_ref, float))
    return base


# ------------------------------------------------------------------ time grid
def knots(t0, n):
    tau = np.arange(t0, T, n)
    if tau[-1] != T - 1:
        tau = np.r_[tau, T - 1]
    g = np.r_[np.diff(tau), 1].astype(float)
    a = (g + 1) / 2.0
    b = (g - 1) / 2.0
    w = a + np.r_[0.0, b[:-1]]                      # minutes carried by each knot
    return tau, g, a, b, w


def to_minutes(z, tau, t0):
    return np.interp(np.arange(t0, T), tau, z)


# ------------------------------------------------------------------ degradation surrogate
def c_thr(delta, SOH, C, Tk, cost_mode="tlw_mrl"):
    w = float(m2.cost_weight(SOH, cost_mode))
    Nf = float(m2.cycle_life(delta, C, Tk))
    return P["C_net"] * w / (Nf * 2.0 * delta * SOH * P["E_nom"])


def delta_fixed_point(thr, dmg, SOH, C, Tk):
    """delta such that c_thr(delta) * thr = C_net w dmg, i.e. thr / (2 delta SOH E N_f(delta)) = dmg."""
    if dmg <= 0 or thr <= 0:
        return None
    K0 = float(m2.cycle_life(1.0, C, Tk))              # N_ref DOD_ref^kD g / AF
    d = (thr / (2.0 * SOH * P["E_nom"] * dmg * K0)) ** (1.0 / (1.0 - P["k_D"]))
    return float(np.clip(d, 0.005, 0.8))


def cell_stats(Pb, Qb, Ta):
    """Throughput-weighted mean cell temperature (K) and mean C-rate as in fastsim2."""
    Pp = np.r_[0.0, Pb[:-1]]; Qp = np.r_[0.0, Qb[:-1]]
    Tc = P["T_set"] + P["gamma_T"] * (Ta - P["T_set"]) + P["k_T"] * np.hypot(Pp, Qp) / S
    a = np.abs(Pb)
    if a.sum() <= 0:
        return 0.0, P["T_set"] + 273.15, float(Tc.max())
    return float(a.mean() / P["E_nom"]), float((a * Tc).sum() / a.sum() + 273.15), float(Tc.max())


# ------------------------------------------------------------------ one convex program
def solve_plan(lin, tau, g, a, b, w, soc0, SOH, Pprev, Qprev, cthr, m_soc=1e-5, verbose=False):
    K = tau.size
    E = SOH * P["E_nom"]
    Pd = cp.Variable(K, nonneg=True); Pc = cp.Variable(K, nonneg=True)
    Q = cp.Variable(K); s = cp.Variable(K, nonneg=True); pinv = cp.Variable(K, nonneg=True)
    soc = cp.Variable(K + 1)
    Pn = Pd - Pc
    e = Pd / P["eta_d"] - P["eta_c"] * Pc
    Mdyn = sp.diags([a, b[:-1]], [0, 1], shape=(K, K), format="csr")
    smin = P["SOC_min"] + m_soc; smax = P["SOC_max"] - m_soc
    lim = S * SOH
    tol = 1.0 - 1e-6
    cons = [soc[0] == soc0, soc[1:] == soc[:-1] - (DT / E) * (Mdyn @ e),
            soc[1:] >= smin, soc[1:] <= smax,
            Pd <= lim, Pc <= lim, Pn <= lim, -Pn <= lim,
            Pn <= lim * (soc[:-1] - smin) / TAPER, -Pn <= lim * (smax - soc[:-1]) / TAPER,
            cp.SOC(s, cp.vstack([Pn, Q]), axis=0), s <= S * tol,
            pinv >= P["loss_l1"] * s + P["loss_l2"] * cp.square(s) / S,
            cp.abs(Pn[0] - Pprev) <= P["rho_P"] * S * tol,
            cp.abs(Q[0] - Qprev) <= P["rho_Q"] * S * tol]
    if K > 1:
        cons += [cp.abs(cp.diff(Pn)) <= g[:-1] * P["rho_P"] * S * tol,
                 cp.abs(cp.diff(Q)) <= g[:-1] * P["rho_Q"] * S * tol]
    dP = Pn - pinv - lin["Pref"]
    dQ = Q - lin["Qref"]
    dPo = Pn - lin["pinv_ref"] - lin["Pref"]                # p_inv frozen (conservative) for overvoltage
    obj_V = 0
    LWb = nw.LW
    # undervoltage pairs
    kk, bb = np.nonzero(lin["V0"][:, 1:] < P["Vmin"] + UV_BAND)
    bb = bb + 1
    nuv = kk.size
    if nuv:
        vu = cp.Variable(nuv, nonneg=True)
        cons.append(vu >= P["Vmin"] - (lin["Vc"][kk, bb] + cp.multiply(lin["dVdP"][kk, bb], dP[kk])
                                       + cp.multiply(lin["dVdQ"][kk, bb], dQ[kk])))
        coef = w[kk] * LWb[bb] / (VSC ** 2 * 60.0)
        obj_V = obj_V + cp.sum_squares(cp.multiply(np.sqrt(coef), vu))
    # overvoltage pairs
    rise = S * np.hypot(lin["dVdP"], lin["dVdQ"])
    ko, bo = np.nonzero((np.maximum(lin["V0"], lin["Vc"]) + rise)[:, 1:] > P["Vmax"])
    bo = bo + 1
    nov = ko.size
    if nov:
        vo = cp.Variable(nov, nonneg=True)
        cons.append(vo >= (lin["Vc"][ko, bo] + cp.multiply(lin["dVdP"][ko, bo], dPo[ko])
                           + cp.multiply(lin["dVdQ"][ko, bo], dQ[ko])) - P["Vmax"])
        coef = w[ko] * LWb[bo] / (VSC ** 2 * 60.0)
        obj_V = obj_V + cp.sum_squares(cp.multiply(np.sqrt(coef), vo))
    # feeder losses: 2nd-order expansion, Hessian projected to PSD
    Lquad = 0
    H = np.stack([np.stack([lin["Lpp"], lin["Lpq"]], -1), np.stack([lin["Lpq"], lin["Lqq"]], -1)], -2)
    lam, U = np.linalg.eigh(H)
    lam = np.clip(lam, 0.0, None)
    for i in range(2):
        r = np.sqrt(0.5 * lam[:, i] * w)
        if np.any(r > 0):
            Lquad = Lquad + cp.sum_squares(cp.multiply(r * U[:, 0, i], dP) + cp.multiply(r * U[:, 1, i], dQ))
    dLlin = cp.sum(cp.multiply(w * lin["Lp"], dP) + cp.multiply(w * lin["Lq"], dQ))
    const_loss = float(np.sum(w * (lin["Lc"] - lin["L0"])))
    closs = P["price_loss"] * DT * (const_loss + dLlin + Lquad + cp.sum(cp.multiply(w, pinv)))
    cdeg = cthr * DT * cp.sum(cp.multiply(w, Pd + Pc))
    JE = cp.square(soc[K] - P["SOC0"])
    obj = sim3.W["V"] * obj_V + sim3.W["d"] * (closs + cdeg) / sim3.COST_REF + sim3.W["E"] * JE
    prob = cp.Problem(cp.Minimize(obj), cons)
    t0 = time.time()
    try:
        prob.solve(solver=cp.CLARABEL, verbose=verbose)
    except cp.error.SolverError:
        prob.solve(solver=cp.CLARABEL, verbose=verbose, tol_gap_abs=1e-6, tol_gap_rel=1e-6,
                   tol_feas=1e-6, max_iter=400)
    wall = time.time() - t0
    if prob.status not in ("optimal", "optimal_inaccurate") or Pn.value is None:
        raise RuntimeError(f"MPC solve failed: {prob.status}")
    Pv = Pn.value; Qv = Q.value; pv = pinv.value
    Vpcc = (lin["Vc"][:, nw.PCC] + lin["dVdP"][:, nw.PCC] * (Pv - pv - lin["Pref"])
            + lin["dVdQ"][:, nw.PCC] * (Qv - lin["Qref"]))
    return dict(P=Pv, Q=Qv, Pd=Pd.value, Pc=Pc.value, s=s.value, pinv=pv, soc=soc.value,
                Vpcc=Vpcc, obj=float(prob.value), JVpred=float(np.asarray(getattr(obj_V, "value", 0.0))),
                thr=float(DT * np.sum(w * (Pd.value + Pc.value))), status=prob.status,
                wall=wall, solve_time=float(prob.solver_stats.solve_time or np.nan),
                nuv=int(nuv), nov=int(nov))


# ------------------------------------------------------------------ replay and own simulation
def single(sc, j):
    s1 = {k: sc[k][j:j + 1] for k in ("mult", "Tamb", "f", "SOH", "hot")}
    if "loss0" in sc:
        s1["loss0"] = sc["loss0"][j:j + 1]
    return s1


def replay(sc1, Pm, Qm, cost_mode="tlw_mrl"):
    return sim3.evaluate("schedule", sc1, sched=(np.atleast_2d(Pm), np.atleast_2d(Qm)),
                         cost_mode=cost_mode, rec=True)


_PRM = fs.make_prm(P, sim3.ESC)


def step_battery(Pr, Qr, soc, Pp, Qp, Ta, SOH):
    """One minute of the plant battery exactly as fastsim2 (filter + SOC update)."""
    Tc = P["T_set"] + P["gamma_T"] * (Ta - P["T_set"]) + P["k_T"] * np.sqrt(Pp * Pp + Qp * Qp) / S
    Pb, Qb = fs.sanity_filter(float(Pr), float(Qr), float(soc), float(Tc), float(SOH), float(Pp), float(Qp), _PRM)
    Eeff = SOH * P["E_nom"]
    if Pb >= 0:
        soc = soc - DT / Eeff * Pb / P["eta_d"]
    else:
        soc = soc - DT / Eeff * P["eta_c"] * Pb
    return Pb, Qb, min(max(soc, 0.0), 1.0)


def check_program(Pm, Qm, SOH, soc0=None, tol=1e-6):
    """Constraint audit of a 1-min program with the plant SOC dynamics (no filter)."""
    soc = P["SOC0"] if soc0 is None else soc0
    socs = [soc]
    Pp = Qp = 0.0
    bad = dict(ramp=0, cap=0, soc=0, taper=0)
    E = SOH * P["E_nom"]
    for t in range(Pm.size):
        p, q = Pm[t], Qm[t]
        if abs(p - Pp) > P["rho_P"] * S + tol or abs(q - Qp) > P["rho_Q"] * S + tol:
            bad["ramp"] += 1
        if p * p + q * q > S * S * (1 + 1e-6):
            bad["cap"] += 1
        pdis = S * SOH * min(max((soc - P["SOC_min"]) / TAPER, 0.0), 1.0)
        pch = S * SOH * min(max((P["SOC_max"] - soc) / TAPER, 0.0), 1.0)
        if p > pdis + tol or -p > pch + tol:
            bad["taper"] += 1
        soc = soc - DT / E * (p / P["eta_d"] if p >= 0 else P["eta_c"] * p)
        if soc < P["SOC_min"] - 1e-6 or soc > P["SOC_max"] + 1e-6:
            bad["soc"] += 1
        socs.append(soc)
        Pp, Qp = p, q
    return bad, np.array(socs)


def _Tk_guess(Ta, dT=2.0):
    return float(np.mean(P["T_set"] + P["gamma_T"] * (Ta - P["T_set"])) + dT + 273.15)


def _verr(sol, tau, Vex, Vfmin):
    """Error of the predicted PCC voltage at the knots vs the exact replay: (all knots,
    knots in a minute with a violation at any bus or a predicted PCC violation)."""
    err = np.abs(sol["Vpcc"] - Vex[tau])
    viol = (Vfmin[tau] < P["Vmin"]) | (sol["Vpcc"] < P["Vmin"]) | (Vex[tau] > P["Vmax"])
    return float(err.max()), float(err[viol].max()) if viol.any() else 0.0


# ------------------------------------------------------------------ 1. oracle MPC
def oracle(sc, j, n=1, delta0=0.2, max_iter=3, cost_mode="tlw_mrl", C0=0.03, dT0=2.0, verbose=False):
    """Perfect-forecast MPC for scenario j. Iterations (max_iter extra solves, shared):
    fixed point of delta_ref and SCP re-linearisation when the PCC voltage error on
    violated knots exceeds 1e-3 pu. Returns the iterate with the lowest replayed J."""
    sc1 = single(sc, j)
    sim3.baseline_losses(sc1)
    SOH = float(sc["SOH"][j]); Ta = sc["Tamb"][j]
    tau, g, a, b, w = knots(0, n)
    mk = sc["mult"][j, tau]
    lin = lin_zero(mk)
    C, Tk = C0, _Tk_guess(Ta, dT0)
    delta = delta0
    hist = []; best = None
    m_soc = 1e-5 if n == 1 else 2e-3
    for it in range(max_iter + 1):
        ct = c_thr(delta, SOH, C, Tk, cost_mode)
        sol = solve_plan(lin, tau, g, a, b, w, P["SOC0"], SOH, 0.0, 0.0, ct, m_soc=m_soc, verbose=verbose)
        Pm = to_minutes(sol["P"], tau, 0); Qm = to_minutes(sol["Q"], tau, 0)
        out = replay(sc1, Pm, Qm, cost_mode)
        Vex = out["V"][0, 0]
        e_all, e_viol = _verr(sol, tau, Vex, out["Vf"][0, 0])
        C_m, Tk_m, Tcmax = cell_stats(out["Pb"][0, 0], out["Qb"][0, 0], Ta)
        dmg = float(out["delta"][0, 0])
        cost_sur = ct * sol["thr"]
        cost_rf = float(out["cost"][0, 0])
        h = dict(it=it, delta=delta, c_thr=ct, J=float(out["J"][0, 0]), JV=float(out["JV"][0, 0]),
                 Jf=float(out["Jf"][0, 0]), obj=sol["obj"], cost_sur=cost_sur, cost_rf=cost_rf,
                 e_all=e_all, e_viol=e_viol, wall=sol["wall"], solve_time=sol["solve_time"],
                 C=C_m, Tk=Tk_m, Tcmax=Tcmax, nuv=sol["nuv"], nov=sol["nov"])
        hist.append(h)
        if verbose:
            print(h)
        if best is None or h["J"] < best["h"]["J"]:
            best = dict(h=h, sol=sol, P=Pm, Q=Qm, out=out)
        if it == max_iter:
            break
        nd = delta_fixed_point(sol["thr"], dmg, SOH, C_m, Tk_m)
        upd_d = nd is not None and abs(nd / delta - 1.0) > 0.05
        relin = e_viol > 1e-3
        if not (upd_d or relin):
            break
        if nd is not None:
            delta = nd
        C, Tk = (C_m, Tk_m) if C_m > 0 else (C, Tk)
        if relin:
            lin = lin_around(mk, sol["P"] - sol["pinv"], sol["Q"], sol["pinv"])
    return dict(P=best["P"], Q=best["Q"], hist=hist, best_it=best["h"]["it"], delta=best["h"]["delta"],
                e_all=best["h"]["e_all"], e_viol=best["h"]["e_viol"], Tcmax=max(h["Tcmax"] for h in hist),
                time=float(sum(h["wall"] for h in hist)), n_solves=len(hist), sol=best["sol"],
                C=best["h"]["C"], Tk=best["h"]["Tk"])


# ------------------------------------------------------------------ 2. receding-horizon MPC
def climatology(tr):
    hot = np.asarray(tr["hot"], bool)
    return dict(mult_norm=tr["mult"][~hot].mean(0), mult_hot=tr["mult"][hot].mean(0),
                Ta_norm=tr["Tamb"][~hot].mean(0), Ta_hot=tr["Tamb"][hot].mean(0))


def forecast(clim_m, mult_now, t0, tau_rel=60.0):
    tt = np.arange(t0, T)
    r0 = mult_now / clim_m[t0]
    return clim_m[tt] * (1.0 + (r0 - 1.0) * np.exp(-(tt - t0) / tau_rel))


def receding(sc, j, clim, delta, C=0.03, dT=2.0, n=5, replan=15, cost_mode="tlw_mrl", tau_rel=60.0,
             relin=True):
    """Receding-horizon MPC: replans every `replan` min to the end of the day with knots
    every n min on the forecast multiplier; applies the first `replan` minutes. The SOC
    at each replanning is the one of an exact replica of the plant battery and filter.
    With relin, the network model is re-linearised around the remainder of the previous
    plan (one SCP step per replanning, on the forecast multiplier)."""
    SOH = float(sc["SOH"][j]); hot = bool(sc["hot"][j])
    cm = clim["mult_hot"] if hot else clim["mult_norm"]
    cT = clim["Ta_hot"] if hot else clim["Ta_norm"]
    ct = c_thr(delta, SOH, C, _Tk_guess(cT, dT), cost_mode)
    mult = sc["mult"][j]; Ta = sc["Tamb"][j]
    Pa = np.zeros(T); Qa = np.zeros(T)
    soc = P["SOC0"]; Pp = Qp = 0.0
    times = []; nfail = 0; ninacc = 0; prev = None; e_pred = []
    for t0 in range(0, T, replan):
        fc = forecast(cm, mult[t0], t0, tau_rel)
        tau, g, a, b, w = knots(t0, n)
        if relin and prev is not None:            # one SCP step per replanning: around the previous plan
            pP = prev[1][tau - prev[0]]; pQ = prev[2][tau - prev[0]]
            sa = np.hypot(pP, pQ)
            pinv = P["loss_l1"] * sa + P["loss_l2"] * sa * sa / S
            lin = lin_around(fc[tau - t0], pP - pinv, pQ, pinv)
        else:
            lin = lin_zero(fc[tau - t0])
        try:
            sol = solve_plan(lin, tau, g, a, b, w, soc, SOH, Pp, Qp, ct, m_soc=2e-3 if n > 1 else 1e-5)
            Pm = to_minutes(sol["P"], tau, t0); Qm = to_minutes(sol["Q"], tau, t0)
            times.append(sol["wall"])
            ninacc += sol["status"] != "optimal"
            e_pred.append((t0, sol["Vpcc"][0]))
            prev = (t0, Pm, Qm)
        except Exception:
            nfail += 1
            if prev is not None:
                Pm = prev[1][t0 - prev[0]:]; Qm = prev[2][t0 - prev[0]:]
            else:
                Pm = np.zeros(T - t0); Qm = np.zeros(T - t0)
        for i in range(min(replan, T - t0)):
            t = t0 + i
            Pa[t] = Pm[i]; Qa[t] = Qm[i]
            Pp, Qp, soc = step_battery(Pa[t], Qa[t], soc, Pp, Qp, Ta[t], SOH)
    return dict(P=Pa, Q=Qa, times=np.array(times), time=float(np.sum(times)), n_solves=len(times),
                n_fail=nfail, n_inacc=int(ninacc), delta=delta, c_thr=ct, Vpred_first=np.array(e_pred))
