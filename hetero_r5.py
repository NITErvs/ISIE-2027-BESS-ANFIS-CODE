"""Heterogeneous, branch-level load factors h[s, t, i] for the R5 robustness test (see robustness_r5.py for the model).
fastsim2.run multiplies the load of bus i by mult[s, t] * h[s, t, i]; without 'hb' in a scenario dict the factor is 1."""
import numpy as np

ZONES = [range(1, 6), range(6, 12), range(12, 18), range(18, 22), range(22, 25), range(25, 33)]
LEVELS = {"moderate": dict(sigma=0.05, lam=2.0, a=0.15, b=0.20, seed=2027),
          "strong": dict(sigma=0.10, lam=3.0, a=0.30, b=0.40, seed=2028)}


def hetero(sc, sigma, lam, a, b, seed, nb=33):
    rng = np.random.default_rng(seed)
    S_, T = sc["mult"].shape
    hb = np.ones((S_, T, nb))
    se = sigma * np.sqrt(1 - 0.98 ** 2)
    for s in range(S_):
        for z in ZONES:
            x = np.empty(T); x[0] = rng.normal(0, sigma)
            e = rng.normal(0, se, T)
            for t in range(1, T):
                x[t] = 0.98 * x[t - 1] + e[t]
            h = 1.0 + x
            for _ in range(rng.poisson(lam)):
                d = int(rng.integers(15, 61)); t0 = int(rng.integers(0, T - d))
                h[t0:t0 + d] += rng.uniform(a, b)
            hb[s][:, list(z)] = np.clip(h, 0.5, None)[:, None]
    out = {k: v for k, v in sc.items() if k != "loss0"}
    out["hb"] = hb
    return out
