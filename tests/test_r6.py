"""R6: TLW cost of another shape ("tlw:lambda,kappa,zeta") and the pinned deployed droop (seeds 1-5)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model2 as m2
import warmstart


def test_tlw_mode_reproduces_default_shape():
    soh = np.linspace(0.8, 1.0, 41)
    assert np.allclose(m2.cost_weight(soh, "tlw:1,5,3"), m2.cost_weight(soh, "tlw_mrl"))


def test_tlw_shapes_bound_w0():
    assert abs(m2.cost_weight(np.array([1.0]), "tlw:1,8,5")[0] - 1.0922) < 1e-3
    assert abs(m2.cost_weight(np.array([1.0]), "tlw:1,2,1")[0] - 2.1716) < 1e-3


def test_deployed_droop_stays_in_seeds_1_to_5():
    best = warmstart.tuned_droop()
    assert best is not None and best[2] in {f"droop_s{s}.npz" for s in range(1, 6)}
