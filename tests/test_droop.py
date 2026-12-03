"""Short tests of the tuned-droop comparator. Run: python3 -m pytest -q tests/test_droop.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import fastsim2 as fs
import model2 as m2
import sim3
import droop_tune as dt


def _small():
    return m2.make_set(7, 1, 1, soh_range=(0.80, 1.00))


def test_std_inside_bounds():
    assert dt.LO.size == dt.HI.size == len(fs.DP_NAMES) == 10
    assert np.all(dt.LO < dt.HI)
    assert np.all(dt.LO <= fs.DP_STD) and np.all(fs.DP_STD <= dt.HI)


def test_fitness_matches_evaluate():
    sc = _small()
    f = sim3.droop_fitness_fn(sc, "tlw_mrl")(fs.DP_STD[None, :])[0]
    J = sim3.evaluate("droop", sc, dp=fs.DP_STD)["J"].mean()
    assert np.isclose(f, J, rtol=1e-12, atol=0)


def test_tiny_run(tmp_path):
    out = str(tmp_path)
    r = dt.run(3, budget=60, out_dir=out, train=_small(), val=m2.make_set(8, 1, 1, soh_range=(0.80, 1.00)))
    p = os.path.join(out, "droop_s3.npz")
    assert os.path.exists(p)
    z = np.load(p)
    for k in ("sel", "best", "fbest", "fsel", "hist", "val_hist", "time", "LO", "HI", "budget"):
        assert k in z.files
    assert z["sel"].shape == (10,)
    assert np.all(z["sel"] >= dt.LO) and np.all(z["sel"] <= dt.HI)
    assert np.isfinite(float(z["fsel"]))
