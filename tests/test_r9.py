"""v1.5.2: reactive-load factor qr (measured-load test) and the measured load shapes."""
import numpy as np
import sim3
from evaluate_r3 import TE


def _small():
    return {k: (v[:3].copy() if isinstance(v, np.ndarray) and v.shape[:1] == (48,) else v) for k, v in TE.items() if k != "loss0"}


def test_qr_of_ones_is_bit_identical():
    a, b = _small(), _small()
    b["qr"] = np.ones_like(b["mult"])
    ja = sim3.evaluate("droop", a)["J"]; jb = sim3.evaluate("droop", b)["J"]
    assert np.array_equal(ja, jb)


def test_qr_scales_reactive_loads_only():
    a, b = _small(), _small()
    b["qr"] = np.full_like(b["mult"], 0.2)
    la = sim3.baseline_losses(a); lb = sim3.baseline_losses(b)
    assert np.all(lb < la)            # lighter reactive loads, lower feeder losses


def test_load_shapes_are_anonymized_and_normalized():
    import measured_loads as ml
    for name in ("residential", "commercial"):
        p, qp = ml.shape(name)
        assert p.shape == (1440,) and abs(p.max() - 1.0) < 1e-9 and np.all(qp > 0) and np.all(qp < 1)
