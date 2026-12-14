"""R4 changes 1-2: filter in the training loop and directional plausibility check.
Run: python3 -m pytest -q tests/test_r4_changes12.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model2 as m2
import fastsim2 as fs
import sim3
from anfis import ANFISSpec

_SC = {}


def _setup():
    if not _SC:
        v = m2.val_set(); sim3.baseline_losses(v)
        spec = ANFISSpec(R=12)
        th = np.random.default_rng(3).uniform(spec.lo, spec.hi, (3, len(spec.lo)))
        _SC.update(val=v, spec=spec, th=th)
    return _SC


def test_prm_defaults_keep_r3():
    prm = fs.make_prm(sim3.P, sim3.ESC)
    assert fs.NPRM == 42 and prm.shape[0] == 42 and prm[fs.I_GCAP] == 0.0 and prm[fs.I_WG] == 0.0   # R7 adds a gain penalty, off by default
    assert prm[fs.I_PDIR] == 0.0 and prm[fs.I_VDIR] == 0.98


def test_alpha_out_default_is_unfiltered_training():
    s = _setup()
    j1 = sim3.fitness_fn(s["spec"], s["val"])(s["th"])
    j2 = sim3.fitness_fn(s["spec"], s["val"], alpha_out=1.0)(s["th"])
    assert np.array_equal(j1, j2)


def test_alpha_out_in_loop_changes_fitness_and_is_finite():
    s = _setup()
    j1 = sim3.fitness_fn(s["spec"], s["val"])(s["th"])
    jf = sim3.fitness_fn(s["spec"], s["val"], alpha_out=0.34)(s["th"])
    assert np.all(np.isfinite(jf)) and not np.array_equal(j1, jf)


def test_directional_check_no_faultfree_flags_droop():
    s = _setup()
    esc = dict(sim3.ESC, pdir=1.0)
    r = sim3.evaluate("droop", s["val"], esc=esc, esc_on=True)
    assert np.all(r["res"][..., fs.R_NFLAG] == 0.0)


def test_directional_check_off_is_identical():
    s = _setup()
    a = sim3.evaluate("anfis", s["val"], s["spec"], s["th"], esc_on=True)
    b = sim3.evaluate("anfis", s["val"], s["spec"], s["th"], esc_on=True, esc=dict(sim3.ESC, pdir=0.0))
    assert np.array_equal(a["J"], b["J"])
