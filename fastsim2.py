"""
Compiled closed-loop simulator, version 2 (numba). Single source of truth for every
result of the R2 study: training fitness, evaluation, fault injection, baselines.

Plant: IEEE 33-bus feeder (net33.py) with an exact AC power flow (backward/forward
sweep) at every 1-min step; BESS at bus PCC. All loads follow one multiplier mult[s, t]; an optional
per-bus factor hb[s, t, i] (v1.3.0, robustness test) multiplies it, and hb of shape (1, 1, 1) means none. An
optional factor qr[s, t] (v1.5.2, measured-load test) multiplies the reactive loads only, to give them a measured
power factor; qr of shape (1, 1) means none, and then every result is bit-identical to v1.5.1.

Controller types: 0 = no BESS, 1 = parametrised droop (dp), 2 = ANFIS,
3 = schedule replay (schP, schQ as raw set-points, e.g. from an MPC).
Fault types (raw controller output of the ANFIS, window [f_t0, f_t0 + f_len)):
  0 none, 1 stuck (P* = +2 S, Q* = -2 S), 2 erratic (uniform in [-3S, 3S]),
  3 NaN outputs, 4 sign inversion, 5 primary voltage sensor stuck at 1.08 pu.
The fallback mode uses the droop parameters dpf (the tuned droop in the paper, decision D31) with its own low-pass filter.

Sign convention: Pb > 0 discharges the battery. The converter losses
p_inv = l1 S + l2 S^2 / S_max (S = |Pb + jQb|) are supplied from the grid side, so
the net active injection into the feeder is Pb - p_inv.
"""
import numpy as np
from numba import njit, prange
from net33 import bfs, branch_losses

# ---------------------------------------------------------------- parameter indices
(I_DT, I_VS, I_VMIN, I_VMAX, I_E, I_S, I_ETAC, I_ETAD, I_SOCMIN, I_SOCMAX, I_SOC0,
 I_RHOP, I_RHOQ, I_KT, I_TMAX, I_NREF, I_DODREF, I_KD, I_KC, I_CREF, I_EAK, I_TREF,
 I_TSET, I_GAMT, I_VSC, I_EPS, I_WIN, I_N1, I_DVS, I_L1, I_L2, I_TOL, I_ITMAX,
 I_ALO, I_PREQ, I_PLM, I_PDIR, I_VDIR, I_GCAP, I_GSP, I_GSQ, I_WG) = range(42)
NPRM = 42

# ---------------------------------------------------------------- result fields
(R_JV, R_JVPCC, R_FD, R_SOCT, R_DELTA, R_MBPCC, R_MBLW, R_MBANY, R_MAANY, R_VMINPCC,
 R_VMINF, R_VMAXF, R_EP, R_EQ, R_LOSSF, R_LOSSI, R_NFLAG, R_TFB, R_TTRIP, R_SOCMIN,
 R_SOCMAX, R_NRAMP, R_NCAP, R_NSOC, R_NBAD, R_MAXDIST, R_GPEN) = range(27)
NRES = 27

# standard droop (IEEE 1547-type curves of the v1 paper) and parameter layout of dp
DP_STD = np.array([0.98, 0.06, 0.44, 0.97, 0.05, 1.0, 0.975, 0.02, 0.5, 0.3])
DP_NAMES = ["Vq1", "wq", "qfrac", "Vd1", "wd", "pdfrac", "Vc0", "wc", "pcfrac", "alpha"]


def make_prm(P, esc=None):
    esc = esc or {}
    prm = np.zeros(NPRM)
    prm[I_DT] = P["dt_h"]; prm[I_VS] = P["V_slack"]
    prm[I_VMIN] = P["Vmin"]; prm[I_VMAX] = P["Vmax"]; prm[I_E] = P["E_nom"]
    prm[I_S] = P["S_max"]; prm[I_ETAC] = P["eta_c"]; prm[I_ETAD] = P["eta_d"]
    prm[I_SOCMIN] = P["SOC_min"]; prm[I_SOCMAX] = P["SOC_max"]; prm[I_SOC0] = P["SOC0"]
    prm[I_RHOP] = P["rho_P"]; prm[I_RHOQ] = P["rho_Q"]; prm[I_KT] = P["k_T"]
    prm[I_TMAX] = P["T_max_cell"]; prm[I_NREF] = P["N_ref"]; prm[I_DODREF] = P["DOD_ref"]
    prm[I_KD] = P["k_D"]; prm[I_KC] = P["k_C"]; prm[I_CREF] = P["C_ref"]
    prm[I_EAK] = P["Ea_over_kB"]; prm[I_TREF] = P["T_ref"]; prm[I_TSET] = P["T_set"]
    prm[I_GAMT] = P["gamma_T"]; prm[I_VSC] = 0.01
    prm[I_EPS] = esc.get("eps", 0.70)
    prm[I_WIN] = esc.get("win", 15)
    prm[I_N1] = esc.get("n1", 10)
    prm[I_DVS] = esc.get("dvs", 0.03)
    prm[I_L1] = P["loss_l1"]; prm[I_L2] = P["loss_l2"]
    prm[I_TOL] = P["pf_tol"]; prm[I_ITMAX] = P["pf_itmax"]
    # R3 (D34): first-order filter on the ANFIS outputs (1 = none; used at evaluation, not in training)
    prm[I_ALO] = esc.get("alpha_out", 1.0)
    # R3 (D35): plausibility judged on the requested set-point (1) or on the applied one (0, R2),
    # with a margin beyond the voltage band (R2: 0.01 pu)
    prm[I_PREQ] = esc.get("plaus_req", 1.0)
    prm[I_PLM] = esc.get("plaus_margin", 0.0)
    # R4 (D41): directional check. In every mode, compare the request with what the fallback droop
    # would do at the measured V: absorbing > 0.1*Smax while V < vdir and the droop would inject.
    prm[I_PDIR] = esc.get("pdir", 0.0)      # 0 = off (R3), 1 = on
    prm[I_VDIR] = esc.get("vdir", 0.98)
    # R7: penalty on the visited loop gain G = -(S_P dP*/dV + S_Q dQ*/dV) above a cap (0 = off, the default)
    prm[I_GCAP] = esc.get("gain_cap", 0.0)
    prm[I_GSP] = esc.get("gain_sp", 0.0); prm[I_GSQ] = esc.get("gain_sq", 0.0)
    prm[I_WG] = esc.get("w_gain", 0.0)
    return prm


# ---------------------------------------------------------------- pieces
@njit(cache=True)
def clip01(z):
    return min(max(z, 0.0), 1.0)


@njit(cache=True)
def droop_p(V, S, dp):
    """Parametrised Volt-VAR (low side) + fixed high side + Volt-Watt.
    dp = [Vq1, wq, qfrac, Vd1, wd, pdfrac, Vc0, wc, pcfrac, alpha]."""
    Q = dp[2] * S * clip01((dp[0] - V) / dp[1])
    if V > 1.02:
        Q -= 0.44 * S * clip01((V - 1.02) / 0.06)
    Pd = dp[5] * S * clip01((dp[3] - V) / dp[4])
    Pc = -dp[8] * S * clip01((V - dp[6]) / dp[7])
    return Pd + Pc, Q


@njit(cache=True)
def droop_soc(V, soc, hour, S, dp, soc0):
    """R3 (D37): optional SOC-restoring term of the 13-parameter droop,
    k_s S sat((SOC - SOC0)/0.4) from hour h_r on, when V > V_r (0.01-pu ramp).
    dp[10] = k_s, dp[11] = h_r (h), dp[12] = V_r (pu). Zero for the 10-parameter droop."""
    if dp.shape[0] < 13:
        return 0.0
    if hour < dp[11]:
        return 0.0
    e = min(max((soc - soc0) / 0.4, -1.0), 1.0)
    return dp[10] * S * e * clip01((V - dp[12]) / 0.01)


@njit(cache=True)
def anfis_eval(c, a, b, p, m, x, R, n):
    wsum = 0.0
    y0 = 0.0
    y1 = 0.0
    for r in range(R):
        w = 1.0
        for i in range(n):
            z = (x[i] - c[m, r, i]) / a[m, r, i]
            az = abs(z)
            if az > 0.0:
                w *= 1.0 / (1.0 + az ** (2.0 * b[m, r, i]))
        l0 = p[m, 0, r, 0]
        l1 = p[m, 1, r, 0]
        for i in range(n):
            l0 += p[m, 0, r, i + 1] * x[i]
            l1 += p[m, 1, r, i + 1] * x[i]
        wsum += w
        y0 += w * l0
        y1 += w * l1
    if wsum < 1e-300:
        return 0.0, 0.0
    return y0 / wsum, y1 / wsum


@njit(cache=True)
def sanity_filter(Pr, Qr, SOC, Tc, SOH, Pp, Qp, prm):
    S = prm[I_S]
    if not np.isfinite(Pr):
        Pr = 0.0
    if not np.isfinite(Qr):
        Qr = 0.0
    # 1) ramp limits (smoothness)
    Pb = min(max(Pr, Pp - prm[I_RHOP] * S), Pp + prm[I_RHOP] * S)
    Qb = min(max(Qr, Qp - prm[I_RHOQ] * S), Qp + prm[I_RHOQ] * S)
    # 2) hard limits override ramps: SOC window (5 % taper), thermal, SOH
    taper = 0.05
    pdis = S * min(max((SOC - prm[I_SOCMIN]) / taper, 0.0), 1.0)
    pch = S * min(max((prm[I_SOCMAX] - SOC) / taper, 0.0), 1.0)
    der = min(max(1.0 - (Tc - prm[I_TMAX]) / 10.0, 0.0), 1.0)
    pdis *= der * SOH
    pch *= der * SOH
    Pb = min(max(Pb, -pch), pdis)
    # 3) apparent-power capability, P has priority
    Pb = min(max(Pb, -S), S)
    qmax = np.sqrt(max(S * S - Pb * Pb, 0.0))
    Qb = min(max(Qb, -qmax), qmax)
    return Pb, Qb


@njit(cache=True)
def rainflow_damage(soc, n_pts, C, Tk, prm):
    """Rainflow (ASTM E1049) on soc[0:n_pts]; damage = sum(count / N_f)."""
    tp = np.empty(n_pts)
    k = 0
    tp[k] = soc[0]; k += 1
    last = 0.0
    for t in range(1, n_pts):
        d = soc[t] - soc[t - 1]
        if abs(d) < 1e-7:
            continue
        s = 1.0 if d > 0 else -1.0
        if last != 0.0 and s != last:
            tp[k] = soc[t - 1]; k += 1
        last = s
    tp[k] = soc[n_pts - 1]; k += 1
    st = np.empty(k)
    ns = 0
    dmg = 0.0
    Nk = prm[I_NREF]
    g = np.exp(-prm[I_KC] * (C - prm[I_CREF]))
    AF = np.exp(prm[I_EAK] * (1.0 / prm[I_TREF] - 1.0 / Tk))
    for j in range(k):
        st[ns] = tp[j]; ns += 1
        while ns >= 3:
            Xr = abs(st[ns - 1] - st[ns - 2])
            Yr = abs(st[ns - 2] - st[ns - 3])
            if Xr < Yr:
                break
            if Yr > 0:
                Nf = Nk * (Yr / prm[I_DODREF]) ** (-prm[I_KD]) * g / AF
            else:
                Nf = 1e300
            if ns == 3:
                dmg += 0.5 / Nf
                st[0] = st[1]; st[1] = st[2]; ns = 2
            else:
                dmg += 1.0 / Nf
                last_v = st[ns - 1]
                ns -= 3
                st[ns] = last_v; ns += 1
    for j in range(ns - 1):
        Yr = abs(st[j + 1] - st[j])
        if Yr > 0:
            dmg += 0.5 / (Nk * (Yr / prm[I_DODREF]) ** (-prm[I_KD]) * g / AF)
    return dmg


@njit(cache=True)
def lcg(state):
    state = (1103515245 * state + 12345) % 2147483648
    return state, state / 2147483648.0


# ---------------------------------------------------------------- kernel
@njit(parallel=True, cache=True)
def run(ctrl, c, a, b, p, mask, dp, dpf, schP, schQ, mult, hb, qr, Ta, fq, SOHv,
        P0, Q0, LW, parent, order, RL, XL, pcc, prm,
        use_filter, esc_on, f_type, f_t0, f_len, rec, res, rV, rVf, rP, rQ, rS, rM):
    M = c.shape[0] if ctrl == 2 else 1
    S_, T = mult.shape
    R = c.shape[1]
    n = c.shape[2]
    NB = P0.shape[0]
    Smax = prm[I_S]
    W = int(prm[I_WIN])
    tol = prm[I_TOL]
    itmax = int(prm[I_ITMAX])
    vmn = prm[I_VMIN]
    vmx = prm[I_VMAX]
    vsc = prm[I_VSC]
    for k in prange(M * S_):
        m = k // S_
        j = k % S_
        SOH = SOHv[j]
        Eeff = SOH * prm[I_E]
        soc = prm[I_SOC0]
        Pp = 0.0
        Qp = 0.0
        # network state: initial solution without BESS at t = 0
        Vc = np.empty(NB, np.complex128)
        Jc = np.zeros(NB, np.complex128)
        Pl = np.empty(NB)
        Ql = np.empty(NB)
        for i in range(NB):
            Vc[i] = prm[I_VS] + 0j
            hf = hb[j, 0, i] if hb.shape[0] > 1 else 1.0
            Pl[i] = P0[i] * mult[j, 0] * hf
            Ql[i] = Q0[i] * mult[j, 0] * hf * (qr[j, 0] if qr.shape[0] > 1 else 1.0)
        nbad = 0.0
        if bfs(Pl, Ql, Vc, Jc, parent, order, RL, XL, tol, itmax) >= itmax:
            nbad += 1.0
        V = abs(Vc[pcc])
        socT = np.empty(T + 1)
        socT[0] = soc
        absP = 0.0
        absPT = 0.0
        absQ = 0.0
        jv = 0.0; jvp = 0.0; fd = 0.0
        mbp = 0.0; mblw = 0.0; mbany = 0.0; maany = 0.0
        vminp = 9.0; vminf = 9.0; vmaxf = 0.0
        lossf = 0.0; lossi = 0.0
        smin = soc; smax = soc
        nflag = 0.0; nramp = 0.0; ncap = 0.0; nsoc = 0.0
        maxd = 0.0
        tfb = -1.0; ttrip = -1.0
        gpen = 0.0                    # R7: accumulated squared excess of the loop gain over its cap
        ngp = 0.0                     # R7: number of steps at which the gain was evaluated (every 5 min)
        mode = 0                      # 0 normal, 1 fallback, 2 tripped
        buf = np.zeros(W)
        bsum = 0.0
        x = np.empty(5)
        Pf = 0.0                      # droop low-pass states
        Qf = 0.0
        Pa = 0.0                      # ANFIS output-filter states (D34)
        Qa = 0.0
        st = (12345 + 7919 * k) % 2147483648
        for t in range(T):
            Tc = prm[I_TSET] + prm[I_GAMT] * (Ta[j, t] - prm[I_TSET]) + prm[I_KT] * np.sqrt(Pp * Pp + Qp * Qp) / Smax
            Vm = V                                    # primary sensor at the PCC
            if f_type == 5 and t >= f_t0 and t < f_t0 + f_len:
                Vm = 1.08
            # ---- controller
            if mode == 2 or ctrl == 0:
                Pr = 0.0; Qr = 0.0
            elif mode == 1:
                Pd_, Qd_ = droop_p(Vm, Smax, dpf)
                Pd_ += droop_soc(Vm, soc, t / 60.0, Smax, dpf, prm[I_SOC0])
                Pf += dpf[9] * (Pd_ - Pf)
                Qf += dpf[9] * (Qd_ - Qf)
                Pr = Pf; Qr = Qf
            elif ctrl == 1:
                Pd_, Qd_ = droop_p(Vm, Smax, dp)
                Pd_ += droop_soc(Vm, soc, t / 60.0, Smax, dp, prm[I_SOC0])
                Pf += dp[9] * (Pd_ - Pf)
                Qf += dp[9] * (Qd_ - Qf)
                Pr = Pf; Qr = Qf
            elif ctrl == 3:
                Pr = schP[j, t]; Qr = schQ[j, t]
            else:
                x[0] = soc
                x[1] = (Vm - 0.90) / 0.20
                x[2] = (fq[j, t] - 59.5) / 1.0
                x[3] = (Ta[j, t] - 20.0) / 20.0
                x[4] = (SOH - 0.80) / 0.20
                for i in range(5):
                    if mask[i] == 0.0:
                        x[i] = 0.5
                y0, y1 = anfis_eval(c, a, b, p, m, x, R, n)
                if prm[I_GCAP] > 0.0 and mask[1] != 0.0 and t % 5 == 0:   # R7: loop gain at the visited state
                    x1 = x[1]
                    x[1] = x1 + 1e-4
                    yp0, yp1 = anfis_eval(c, a, b, p, m, x, R, n)
                    x[1] = x1 - 1e-4
                    ym0, ym1 = anfis_eval(c, a, b, p, m, x, R, n)
                    x[1] = x1
                    g_ = -(prm[I_GSP] * (yp0 - ym0) + prm[I_GSQ] * (yp1 - ym1)) / 2e-4 * Smax / 0.20
                    ngp += 1.0
                    if g_ > prm[I_GCAP]:
                        gpen += (g_ - prm[I_GCAP]) ** 2
                Pr = Smax * y0; Qr = Smax * y1
                if prm[I_ALO] < 1.0:          # D34: same first-order form as the droop's filter
                    Pa += prm[I_ALO] * (Pr - Pa)
                    Qa += prm[I_ALO] * (Qr - Qa)
                    Pr = Pa; Qr = Qa
                if f_type > 0 and f_type < 5 and t >= f_t0 and t < f_t0 + f_len:
                    if f_type == 1:
                        Pr = 2.0 * Smax; Qr = -2.0 * Smax
                    elif f_type == 2:
                        st, u1 = lcg(st)
                        st, u2 = lcg(st)
                        Pr = (2.0 * u1 - 1.0) * 3.0 * Smax
                        Qr = (2.0 * u2 - 1.0) * 3.0 * Smax
                    elif f_type == 3:
                        Pr = np.nan; Qr = np.nan
                    elif f_type == 4:
                        Pr = -Pr; Qr = -Qr
            # ---- safety layer
            if mode == 2:
                Pb = 0.0; Qb = 0.0
            elif use_filter:
                Pb, Qb = sanity_filter(Pr, Qr, soc, Tc, SOH, Pp, Qp, prm)
            else:
                Pb = Pr if np.isfinite(Pr) else 0.0
                Qb = Qr if np.isfinite(Qr) else 0.0
                Pb = min(max(Pb, -Smax), Smax)        # inverter hardware limit only
                Qb = min(max(Qb, -Smax), Smax)
            # ---- escalation (rogue detection)
            if np.isfinite(Pr) and np.isfinite(Qr):
                rr_ = np.sqrt(Pr * Pr + Qr * Qr)
                dist = max(rr_ - Smax, 0.0) / Smax
            else:
                dist = 10.0
            if mode == 0 and dist > maxd:
                maxd = dist
            if prm[I_PREQ] > 0.5:                     # D35: the request (under fallback: the droop's)
                Pj = Pr; Qj = Qr
            else:                                     # R2: the applied set-point
                Pj = Pb; Qj = Qb
            mg = prm[I_PLM]
            plaus = ((Vm < vmn - mg) and (Pj < -0.1 * Smax or Qj < -0.1 * Smax)) or \
                    ((Vm > vmx + mg) and (Pj > 0.1 * Smax or Qj > 0.1 * Smax))
            if prm[I_PDIR] > 0.5 and Vm < prm[I_VDIR]:
                Pd2, Qd2 = droop_p(Vm, Smax, dpf)
                Pd2 += droop_soc(Vm, soc, t / 60.0, Smax, dpf, prm[I_SOC0])
                if (Pj < -0.1 * Smax and Pd2 > 0.0) or (Qj < -0.1 * Smax and Qd2 > 0.0):
                    plaus = True
            disagree = abs(Vm - V) > prm[I_DVS]          # redundant sensor reads true V
            flag = 1.0 if (dist > prm[I_EPS] or plaus or disagree) else 0.0
            if mode < 2:
                nflag += flag
            bsum += flag - buf[t % W]
            buf[t % W] = flag
            if esc_on and mode < 2 and bsum >= prm[I_N1]:
                if mode == 0 and ctrl >= 2:
                    mode = 1; tfb = t
                else:
                    mode = 2; ttrip = t
                    Pb = 0.0; Qb = 0.0
                for i in range(W):
                    buf[i] = 0.0
                bsum = 0.0
            # ---- diagnostics on applied set-points
            if abs(Pb - Pp) > prm[I_RHOP] * Smax + 1e-9 or abs(Qb - Qp) > prm[I_RHOQ] * Smax + 1e-9:
                nramp += 1.0
            if Pb * Pb + Qb * Qb > Smax * Smax * (1.0 + 1e-9):
                ncap += 1.0
            fd += ((Pr - Pb) ** 2 + (Qr - Qb) ** 2) / (Smax * Smax) if np.isfinite(Pr) and np.isfinite(Qr) else 100.0
            # ---- battery
            if Pb >= 0:
                soc = soc - prm[I_DT] / Eeff * Pb / prm[I_ETAD]
            else:
                soc = soc - prm[I_DT] / Eeff * prm[I_ETAC] * Pb
            if soc < 0.0:
                soc = 0.0
            if soc > 1.0:
                soc = 1.0
            if soc < prm[I_SOCMIN] - 1e-6 or soc > prm[I_SOCMAX] + 1e-6:
                nsoc += 1.0
            # ---- converter losses and network (exact AC power flow)
            Sap = np.sqrt(Pb * Pb + Qb * Qb)
            pinv = prm[I_L1] * Sap + prm[I_L2] * Sap * Sap / Smax
            for i in range(NB):
                hf = hb[j, t, i] if hb.shape[0] > 1 else 1.0
                Pl[i] = P0[i] * mult[j, t] * hf
                Ql[i] = Q0[i] * mult[j, t] * hf * (qr[j, t] if qr.shape[0] > 1 else 1.0)
            Pl[pcc] -= Pb - pinv
            Ql[pcc] -= Qb
            if bfs(Pl, Ql, Vc, Jc, parent, order, RL, XL, tol, itmax) >= itmax:
                nbad += 1.0
            lossf += branch_losses(Jc, RL) * prm[I_DT]
            lossi += pinv * prm[I_DT]
            # ---- voltage quality: all buses (load weighted) and PCC
            vlo = 9.0
            below = False
            above = False
            for i in range(1, NB):
                vb = abs(Vc[i])
                if vb < vlo:
                    vlo = vb
                if vb > vmaxf:
                    vmaxf = vb
                if vb < vmn:
                    below = True
                    jv += LW[i] * ((vmn - vb) / vsc) ** 2
                    mblw += LW[i]
                elif vb > vmx:
                    above = True
                    jv += LW[i] * ((vb - vmx) / vsc) ** 2
            if below:
                mbany += 1.0
            if above:
                maany += 1.0
            if vlo < vminf:
                vminf = vlo
            V = abs(Vc[pcc])
            vv = max(vmn - V, 0.0) + max(V - vmx, 0.0)
            jvp += (vv / vsc) ** 2
            if V < vmn:
                mbp += 1.0
            if V < vminp:
                vminp = V
            smin = min(smin, soc); smax = max(smax, soc)
            absP += abs(Pb) * prm[I_DT]
            absPT += abs(Pb) * Tc
            absQ += abs(Qb) * prm[I_DT]
            socT[t + 1] = soc
            Pp = Pb; Qp = Qb
            if rec:
                rV[m, j, t] = V; rVf[m, j, t] = vlo; rP[m, j, t] = Pb; rQ[m, j, t] = Qb
                rS[m, j, t] = soc; rM[m, j, t] = mode
        # ---- degradation of the day
        thr = absP / prm[I_DT]
        if thr > 0:
            C = (absP / (T * prm[I_DT])) / prm[I_E]
            Tm = absPT / thr
        else:
            C = 0.0
            Tm = prm[I_TSET]
        dmg = rainflow_damage(socT, T + 1, C, Tm + 273.15, prm)
        res[m, j, R_JV] = jv / 60.0
        res[m, j, R_JVPCC] = jvp / 60.0
        res[m, j, R_FD] = fd / 60.0
        res[m, j, R_SOCT] = soc
        res[m, j, R_DELTA] = dmg
        res[m, j, R_MBPCC] = mbp
        res[m, j, R_MBLW] = mblw
        res[m, j, R_MBANY] = mbany
        res[m, j, R_MAANY] = maany
        res[m, j, R_VMINPCC] = vminp
        res[m, j, R_VMINF] = vminf
        res[m, j, R_VMAXF] = vmaxf
        res[m, j, R_EP] = absP
        res[m, j, R_EQ] = absQ
        res[m, j, R_LOSSF] = lossf
        res[m, j, R_LOSSI] = lossi
        res[m, j, R_NFLAG] = nflag
        res[m, j, R_TFB] = tfb
        res[m, j, R_TTRIP] = ttrip
        res[m, j, R_SOCMIN] = smin
        res[m, j, R_SOCMAX] = smax
        res[m, j, R_NRAMP] = nramp
        res[m, j, R_NCAP] = ncap
        res[m, j, R_NSOC] = nsoc
        res[m, j, R_NBAD] = nbad
        res[m, j, R_MAXDIST] = maxd
        res[m, j, R_GPEN] = gpen / ngp if ngp > 0.0 else 0.0
