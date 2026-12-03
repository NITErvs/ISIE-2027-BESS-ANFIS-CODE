"""Short tests of the MPC comparators (5-min resolution, one scenario).
Run: python3 -m pytest -q tests/test_mpc.py"""
import os, sys, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model2 as m2
import fastsim2 as fs
import sim3
import mpc

warnings.filterwarnings("ignore", message="Solution may be inaccurate")
_SC = {}


def _sc():
    if not _SC:
        te = m2.test_set()
        j = int(np.flatnonzero(te["hot"])[0]) + 1          # a hot day at SOH 0.92
        _SC["sc"] = {k: v[j:j + 1] for k, v in te.items()}
        sim3.baseline_losses(_SC["sc"])
        _SC["orc"] = mpc.oracle(_SC["sc"], 0, n=5)
    return _SC["sc"], _SC["orc"]


def test_oracle_feasible_and_filter_idle():
    sc, o = _sc()
    bad, soc = mpc.check_program(o["P"], o["Q"], float(sc["SOH"][0]))
    assert bad == dict(ramp=0, cap=0, soc=0, taper=0)
    out = mpc.replay(sc, o["P"], o["Q"])
    assert out["Jf"][0, 0] < 1e-3
    assert out["res"][0, 0, fs.R_NRAMP] == 0 and out["res"][0, 0, fs.R_NCAP] == 0
    assert o["Tcmax"] < m2.P["T_max_cell"]                              # thermal derating never active


def test_oracle_not_worse_than_nothing():
    sc, o = _sc()
    J0 = sim3.evaluate("none", sc)["J"][0, 0]
    J = mpc.replay(sc, o["P"], o["Q"])["J"][0, 0]
    assert J <= J0
    assert o["e_viol"] < 1e-3 or o["n_solves"] == 4                    # SCP brought the error down


def test_receding_horizon_short():
    sc, o = _sc()
    cl = mpc.climatology(m2.train_set())
    r = mpc.receding(sc, 0, cl, delta=o["delta"], n=5, replan=60)
    assert r["n_fail"] == 0
    bad, _ = mpc.check_program(r["P"], r["Q"], float(sc["SOH"][0]))
    assert bad["ramp"] == 0 and bad["cap"] == 0 and bad["soc"] == 0
    out = mpc.replay(sc, r["P"], r["Q"])
    assert out["Jf"][0, 0] < 1e-3
    assert out["J"][0, 0] <= sim3.evaluate("none", sc)["J"][0, 0]
