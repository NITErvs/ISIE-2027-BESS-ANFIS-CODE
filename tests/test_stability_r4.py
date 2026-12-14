"""R4: the onset gain of the 1-min loop on the exact AC feeder matches -1 < G < 2/alpha - 1 (stability_r4.py)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import stability_r4 as st


def test_onset_matches_condition():
    for alpha in (1.0, 0.34):
        lim = 2 / alpha - 1
        assert not st.grows(0.97 * lim, alpha, 1.0)
        assert st.grows(1.03 * lim, alpha, 1.0)
