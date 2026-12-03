"""Core tests of the R2 simulator. Run: python3 -m pytest -q tests/test_core.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import net33 as nw
import model2 as m2
import fastsim2 as fs
import sim3


def _pp_solve(mult, pinj, qinj):
    import pandapower as pp, pandapower.networks as pn
    net = pn.case33bw()
    net.ext_grid.vm_pu = nw.V_SLACK
    net.load.p_mw *= mult; net.load.q_mvar *= mult
    pp.create_sgen(net, nw.PCC, p_mw=pinj, q_mvar=qinj)
    pp.runpp(net, tolerance_mva=1e-11, max_iteration=50)
    return net.res_bus.vm_pu.values, net.res_line.pl_mw.sum()


def test_bfs_matches_pandapower():
    rng = np.random.default_rng(1)
    for _ in range(6):
        mult = rng.uniform(0.4, 1.4); pinj = rng.uniform(-0.5, 0.5); qinj = rng.uniform(-0.5, 0.5)
        V, L, it = nw.solve(mult, pinj, qinj)
        Vp, Lp = _pp_solve(mult, pinj, qinj)
        assert it < 100
        assert np.max(np.abs(V - Vp)) < 1e-8, np.max(np.abs(V - Vp))
        assert abs(L - Lp) < 1e-8, (L, Lp)


def _one_day(seed=3):
    sc = m2.make_set(seed, 1, 0, soh_levels=[0.92])
    return sc


def test_kernel_no_bess_matches_direct_solution():
    sc = _one_day()
    out = sim3.evaluate("none", sc, rec=True)
    Vk = out["V"][0, 0]
    for t in (0, 300, 720, 900, 1439):
        V, L, _ = nw.solve(sc["mult"][0, t], 0.0, 0.0, tol=1e-12)
        assert abs(Vk[t] - V[nw.PCC]) < 2e-6
    # losses of the day equal the sum of per-step losses
    L = sum(nw.solve(sc["mult"][0, t], 0.0, 0.0)[1] for t in range(0, 1440)) / 60.0
    assert abs(out["res"][0, 0, fs.R_LOSSF] - L) < 1e-6
    assert out["res"][0, 0, fs.R_NBAD] == 0


def test_schedule_soc_and_converter_losses():
    sc = _one_day()
    T = sc["mult"].shape[1]
    Pb = np.zeros((1, T)); Qb = np.zeros((1, T))
    Pb[0, 600:660] = 0.2                      # discharge 0.2 pu for 1 h
    Qb[0, :] = 0.3                            # constant reactive injection
    out = sim3.evaluate("schedule", sc, sched=(Pb, Qb), rec=True)
    soc = out["SOC"][0, 0]
    E = m2.P["E_nom"] * 0.92
    expect = m2.P["SOC0"] - 0.2 / 60 * 60 / E / m2.P["eta_d"]
    assert abs(soc[-1] - expect) < 1e-9
    S = np.sqrt(out["Pb"][0, 0] ** 2 + out["Qb"][0, 0] ** 2)
    pinv = m2.P["loss_l1"] * S + m2.P["loss_l2"] * S ** 2 / m2.P["S_max"]
    assert abs(out["res"][0, 0, fs.R_LOSSI] - pinv.sum() / 60) < 1e-9
    # at t = 630 the net injection is Pb - p_inv and the PCC voltage matches the direct solution
    t = 630
    V, _, _ = nw.solve(sc["mult"][0, t], out["Pb"][0, 0, t] - pinv[t], out["Qb"][0, 0, t], tol=1e-12)
    assert abs(out["V"][0, 0, t] - V[nw.PCC]) < 2e-6


def _droop_v1(V, S):
    """Standard Volt-VAR/Volt-Watt droop of the first version (reference copy, pure Python)."""
    if V <= 0.92:
        Q = 0.44 * S
    elif V < 0.98:
        Q = 0.44 * S * (0.98 - V) / 0.06
    elif V <= 1.02:
        Q = 0.0
    elif V < 1.08:
        Q = -0.44 * S * (V - 1.02) / 0.06
    else:
        Q = -0.44 * S
    Pd = S * min(max((0.97 - V) / 0.05, 0.0), 1.0)
    Pc = -0.5 * S * min(max((V - 0.975) / 0.02, 0.0), 1.0)
    return Pd + Pc, Q


def test_standard_droop_equals_v1():
    for V in np.linspace(0.88, 1.10, 221):
        a = _droop_v1(V, 0.5); b = fs.droop_p(V, 0.5, fs.DP_STD)
        assert abs(a[0] - b[0]) < 1e-12 and abs(a[1] - b[1]) < 1e-12


def test_filter_limits_and_determinism():
    from anfis import ANFISSpec
    spec = ANFISSpec(R=12)
    rng = np.random.default_rng(0)
    theta = spec.lo + rng.random((4, spec.lo.size)) * (spec.hi - spec.lo)
    sc = m2.make_set(7, 1, 1, soh_levels=[1.0, 0.84])
    o1 = sim3.evaluate("anfis", sc, spec, theta)
    o2 = sim3.evaluate("anfis", sc, spec, theta)
    assert np.array_equal(o1["J"], o2["J"])
    assert np.all(o1["res"][:, :, fs.R_NSOC] == 0)
    assert np.all(o1["res"][:, :, fs.R_NCAP] == 0)
    assert np.all(o1["res"][:, :, fs.R_NBAD] == 0)
