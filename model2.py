"""
Model parameters and scenario generation for the R2 study (IEEE 33-bus feeder).

Units: per unit on S_base = 1 MVA (MW, Mvar, MWh are pu, pu*h). Step: 1 min.
Plant data: see net33.py (Baran & Wu feeder, substation at V_slack).
Degradation and TLW parameters are illustrative (decision D22) and must be
reported as such; N_ref and k_D are from Omar et al. 2014 (decision D24).
"""
import numpy as np

P = dict(
    dt_h=1.0 / 60.0, T=1440,
    V_slack=1.03,                 # regulated substation voltage (D14)
    Vmin=0.95, Vmax=1.05,
    # BESS at bus 18 (index 17) (D15)
    E_nom=2.0, S_max=0.5,
    eta_c=0.98, eta_d=0.98,       # cell efficiencies; converter losses separate (D17)
    loss_l1=0.01, loss_l2=0.01,   # p_inv = l1 S + l2 S^2 / S_max (98 % at rated power)
    price_loss=120.0,             # USD/MWh for feeder + converter losses (D18)
    SOC_min=0.10, SOC_max=0.90, SOC0=0.50,
    rho_P=0.05, rho_Q=0.10,
    k_T=4.0, T_set=25.0, gamma_T=0.3, T_max_cell=45.0,
    # cycle life (Omar et al. 2014) and stress factors (illustrative)
    N_ref=3221.0, DOD_ref=0.8, k_D=1.72,
    k_C=0.30, C_ref=0.25,
    Ea_over_kB=5800.0, T_ref=298.15,
    SOH_EOL=0.80,
    C_net=500_000.0,
    tlw_lambda=1.0, tlw_k=5.0, tlw_alpha=3.0,
    # R3 (D36): constant weight of the scale-matched linear control = mean of the TLW weight w(x)
    # over the 80 training days (1.842; population mean over SOH ~ U[0.80, 1.00]: 1.790)
    w_const=1.84,
    # power flow
    pf_tol=1e-6, pf_itmax=50,
    # load multiplier = load_scale * base profile; calibrated by calib_load.py (D20):
    # 300 min/day below 0.95 pu at the PCC on an average normal training day without BESS
    load_scale=1.0552,
)


# --------------------------------------------------------------------------
# Synthetic daily profiles (same shapes as the v1 paper, used as a multiplier)
# --------------------------------------------------------------------------
def base_profile(rng, hot=False):
    T = P["T"]
    h = np.arange(T) / 60.0
    Tamb = 25.5 + 6.5 * np.clip(np.sin(np.pi * (h - 7.0) / 14.0), 0.0, None)
    if hot:
        Tamb = Tamb + 3.0
    res = 0.45 + 0.25 * np.exp(-0.5 * ((h - 19.5) / 1.6) ** 2) + 0.10 * np.exp(-0.5 * ((h - 7.5) / 1.2) ** 2)
    ac_shape = 1.0 / (1.0 + np.exp(-(h - 10.5) * 2.5)) * 1.0 / (1.0 + np.exp((h - 16.5) * 2.5))
    ac = 0.55 * ac_shape * (1.0 + 0.06 * np.clip(Tamb - 30.0, 0, None))
    if hot:
        ac *= 1.15
    e = np.zeros(T)
    w = rng.normal(0, 0.006, T)
    for t in range(1, T):
        e[t] = 0.98 * e[t - 1] + w[t]
    scale = rng.uniform(0.95, 1.05)
    base = scale * (res + ac) * (1.0 + e)
    fn = np.zeros(T)
    wf = rng.normal(0, 0.003, T)
    for t in range(1, T):
        fn[t] = 0.95 * fn[t - 1] + wf[t]
    return base, Tamb, 60.0 + fn


def make_set(seed, n_normal, n_hot, soh_levels=None, soh_range=None):
    """Days x SOH. With soh_levels: every day at every level (test set).
    With soh_range: one SOH per day drawn uniformly (training/validation sets)."""
    rng = np.random.default_rng(seed)
    days = [base_profile(rng, False) for _ in range(n_normal)]
    days += [base_profile(rng, True) for _ in range(n_hot)]
    hot = [False] * n_normal + [True] * n_hot
    out = {k: [] for k in ("mult", "Tamb", "f", "SOH", "hot")}
    for d, hh in zip(days, hot):
        levels = soh_levels if soh_levels is not None else [rng.uniform(*soh_range)]
        for s in levels:
            out["mult"].append(P["load_scale"] * d[0]); out["Tamb"].append(d[1]); out["f"].append(d[2])
            out["SOH"].append(s); out["hot"].append(hh)
    return {k: np.array(v) for k, v in out.items()}


def train_set():
    return make_set(21, 40, 40, soh_range=(0.80, 1.00))


def val_set():
    return make_set(55, 5, 5, soh_range=(0.80, 1.00))


def test_set():
    return make_set(99, 8, 8, soh_levels=[1.00, 0.92, 0.84])


# --------------------------------------------------------------------------
# Cycle life (used by the MPC surrogate) and Topp-Leone Weibull cost weight
# --------------------------------------------------------------------------
def cycle_life(DOD, C=None, Tk=None):
    C = P["C_ref"] if C is None else C
    Tk = P["T_ref"] if Tk is None else Tk
    N = P["N_ref"] * (np.asarray(DOD) / P["DOD_ref"]) ** (-P["k_D"])
    g = np.exp(-P["k_C"] * (C - P["C_ref"]))
    AF = np.exp(P["Ea_over_kB"] * (1.0 / P["T_ref"] - 1.0 / Tk))
    return N * g / AF


def tlw_pdf_cdf(x, lam=None, k=None, alpha=None, survival=False):
    """Topp-Leone Weibull on [0,1] (Weibull baseline truncated to [0,1]);
    1-G and 1-F are formed directly (numerically stable)."""
    lam = P["tlw_lambda"] if lam is None else lam
    k = P["tlw_k"] if k is None else k
    alpha = P["tlw_alpha"] if alpha is None else alpha
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    e1 = np.exp(-(1.0 / lam) ** k)
    Z = -np.expm1(-(1.0 / lam) ** k)
    ex = np.exp(-(x / lam) ** k)
    oneG = (ex - e1) / Z
    g = (k / lam) * (x / lam) ** (k - 1) * ex / Z
    oneH = oneG ** 2
    H = 1.0 - oneH
    F = H ** alpha
    with np.errstate(divide="ignore"):
        Sv = -np.expm1(alpha * np.log1p(-oneH))
    f = 2.0 * alpha * g * oneG * np.where(H > 0, H, 1e-300) ** (alpha - 1.0)
    if survival:
        return f, F, Sv
    return f, F


def damage_index(SOH):
    return (1.0 - np.asarray(SOH, float)) / (1.0 - P["SOH_EOL"])


_GRIDS = {}


def mrl_weight(x, lam=None, k=None, alpha=None):
    """w(x) = (1-x)/m(x), m(x) = int_x^1 S(u) du / S(x), on a grid geometric in
    (1-x) near the bound so that the quadratic decay of S is resolved (w -> 3)."""
    key = (P["tlw_lambda"] if lam is None else lam, P["tlw_k"] if k is None else k,
           P["tlw_alpha"] if alpha is None else alpha)
    if key not in _GRIDS:
        geo = 1.0 - np.logspace(-1, -14, 6000)
        xs = np.unique(np.r_[np.linspace(0.0, 0.9, 9001), geo, 1.0])
        _, _, S = tlw_pdf_cdf(xs, *key, survival=True)
        seg = 0.5 * (S[1:] + S[:-1]) * np.diff(xs)
        tail = np.r_[np.cumsum(seg[::-1])[::-1], 0.0]
        ok = S > 1e-280
        w = np.full(xs.size, np.nan)
        w[ok] = (1.0 - xs[ok]) * S[ok] / np.maximum(tail[ok], 1e-300)
        last = np.flatnonzero(np.isfinite(w))[-1]
        w[last + 1:] = 3.0 if abs(w[last] - 3.0) < 0.05 else w[last]
        _GRIDS[key] = (xs, w)
    xs, w = _GRIDS[key]
    return np.interp(np.clip(x, 0, 1), xs, w)


def cost_weight(SOH, mode="tlw_mrl"):
    x = damage_index(SOH)
    if mode == "linear":
        return np.ones_like(np.asarray(x, float))
    if mode == "linear_c":                 # D36: linear cost with a constant weight
        return np.full_like(np.asarray(x, float), P["w_const"])
    if mode == "tlw_mrl":
        return mrl_weight(x)
    if mode.startswith("tlw:"):            # R6: TLW law of another shape, "tlw:lambda,kappa,zeta"
        lam, k, a = (float(v) for v in mode[4:].split(","))
        return mrl_weight(x, lam, k, a)
    raise ValueError(mode)


def degradation_cost(delta, SOH, mode="tlw_mrl"):
    return P["C_net"] * cost_weight(SOH, mode) * delta
