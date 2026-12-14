"""R5: per-bus load factors (hetero_r5.py, fastsim2.run's hb argument).
Without hb, or with hb = 1 everywhere, the simulation is the homogeneous benchmark; the generator is reproducible and
gives one factor per zone, with the substation bus (index 0) left at 1."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sim3
from evaluate_r3 import TE, OUT
from hetero_r5 import ZONES, LEVELS, hetero

SUB = {k: v[:2] for k, v in TE.items()}          # two test days keep the test short
DP = np.load(os.path.join(OUT, "droop_s1.npz"))["sel"]


def _J(sc):
    sim3.baseline_losses(sc)
    return sim3.evaluate("droop", sc, dp=DP)


def test_ones_reproduce_homogeneous():
    a = _J(dict(SUB))
    b = _J(dict(SUB, hb=np.ones((2, SUB["mult"].shape[1], 33))))
    assert np.array_equal(a["res"], b["res"]) and np.array_equal(a["J"], b["J"])


def test_generator_reproducible_and_zonal():
    c = LEVELS["moderate"]
    h1 = hetero(SUB, c["sigma"], c["lam"], c["a"], c["b"], c["seed"])["hb"]
    h2 = hetero(SUB, c["sigma"], c["lam"], c["a"], c["b"], c["seed"])["hb"]
    assert np.array_equal(h1, h2)
    assert np.all(h1[:, :, 0] == 1.0)
    for z in ZONES:
        blk = h1[:, :, list(z)]
        assert np.all(blk == blk[:, :, :1])
    assert abs(h1[:, :, 1:].mean() - 1) < 0.05


def test_full_generator_matches_recorded_summary():
    R = json.load(open(os.path.join(OUT, "robustness_r5.json")))
    for lev, c in LEVELS.items():
        hb = hetero(TE, c["sigma"], c["lam"], c["a"], c["b"], c["seed"])["hb"]
        assert abs(hb[:, :, 1:].mean() - R["results"][lev]["load"]["mean_factor"]) < 1e-12
        assert abs(hb.max() - R["results"][lev]["load"]["max_factor"]) < 1e-12


def test_heterogeneous_loads_change_the_result():
    c = LEVELS["strong"]
    a = _J(dict(SUB))
    b = _J(hetero(SUB, c["sigma"], c["lam"], c["a"], c["b"], c["seed"]))
    assert not np.allclose(a["J"], b["J"])
