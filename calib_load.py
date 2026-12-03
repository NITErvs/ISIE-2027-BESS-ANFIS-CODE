"""Decision D20: choose the load multiplier scale so that, without the BESS, the PCC
(bus 18) stays below 0.95 pu for 300 min on an average normal training day, as the
synthetic feeder of the v1 paper did (309 min). Prints the value to copy into model2.P."""
import numpy as np
import model2 as m2
import sim3
import fastsim2 as fs


def minutes_below(scale):
    m2.P["load_scale"] = scale
    sc = m2.make_set(21, 40, 0, soh_range=(0.8, 1.0))   # the normal days of the training set
    out = sim3.evaluate("none", sc)
    return out["res"][0, :, fs.R_MBPCC].mean()


lo, hi = 0.6, 1.4
for _ in range(40):
    mid = 0.5 * (lo + hi)
    if minutes_below(mid) < 300.0:
        lo = mid
    else:
        hi = mid
scale = round(0.5 * (lo + hi), 4)
m2.P["load_scale"] = scale
for name, sc in (("train", m2.train_set()), ("val", m2.val_set()), ("test", m2.test_set())):
    o = sim3.evaluate("none", sc)
    r = o["res"][0]
    hot = sc["hot"]
    print(f"{name:5s} PCC min below: normal {r[~hot, fs.R_MBPCC].mean():.0f}  hot {r[hot, fs.R_MBPCC].mean():.0f} | "
          f"any bus below: normal {r[~hot, fs.R_MBANY].mean():.0f} hot {r[hot, fs.R_MBANY].mean():.0f} | "
          f"load-weighted min below: normal {r[~hot, fs.R_MBLW].mean():.0f} hot {r[hot, fs.R_MBLW].mean():.0f} | "
          f"Vmin PCC {r[:, fs.R_VMINPCC].min():.4f}  feeder losses {r[:, fs.R_LOSSF].mean():.3f} MWh/day | "
          f"peak mult {sc['mult'].max():.3f}")
print("load_scale =", scale)
