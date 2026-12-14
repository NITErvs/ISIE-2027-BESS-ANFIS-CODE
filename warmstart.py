"""Informed start of the ANFIS (decision D29): least-squares imitation of the tuned droop.
1) The tuned droop (lowest validation cost among its seeds) is simulated on the training
   days; the ANFIS inputs x_t, as the controller sees them, and the applied set-points u_t
   are recorded (every 2nd minute).
2) Premises: 12 scatter rules from k-means on x (centres), 1.5 x the per-cluster spread
   (widths, clipped to the search bounds) and b = 2.
3) Consequents: bounded least squares (the LSE step of the ANFIS hybrid learning rule)
   so that the ANFIS output reproduces u_t / S_max within the search bounds.
The closed-loop search then starts from this point (see optim2.pso, argument init)."""
import glob, os
import numpy as np
from scipy.optimize import lsq_linear
from scipy.cluster.vq import kmeans2
import model2 as m2
from model2 import P
import sim3
from anfis import ANFISSpec, N_IN

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
SPEC = ANFISSpec(R=12)
R3_DROOP_SEEDS = range(1, 6)        # the tuned droop of the paper is the best of these five


def tuned_droop():
    best = None
    for f in sorted(glob.glob(os.path.join(OUT, "droop_s*.npz"))):
        if R3_DROOP_SEEDS and not any(f.endswith(f"droop_s{s}.npz") for s in R3_DROOP_SEEDS):
            continue                       # R6: start and fallback stay the R3 choice when seeds 6-10 exist
        d = np.load(f)
        if best is None or float(d["fsel"]) < best[0]:
            best = (float(d["fsel"]), d["sel"].copy(), os.path.basename(f))
    return best


def _features(sc, o, mask):
    S_, T = sc["mult"].shape
    V = o["V"][0]; SOC = o["SOC"][0]
    Vm = np.concatenate([V[:, :1], V[:, :-1]], axis=1)              # sensor: end of previous step
    SOCb = np.concatenate([np.full((S_, 1), P["SOC0"]), SOC[:, :-1]], axis=1)
    x = np.stack([SOCb, (Vm - 0.90) / 0.20, (sc["f"] - 59.5) / 1.0, (sc["Tamb"] - 20.0) / 20.0,
                  np.broadcast_to(((sc["SOH"] - 0.80) / 0.20)[:, None], (S_, T))], axis=-1)
    for i in range(N_IN):
        if mask[i] == 0:
            x[..., i] = 0.5
    return x


def build(mask=(1, 1, 1, 1, 1), sc=None, step=2, seed=0):
    mask = np.asarray(mask, float)
    sc = m2.train_set() if sc is None else sc
    fsel, dp, name = tuned_droop()
    o = sim3.evaluate("droop", sc, dp=dp, rec=True)
    x = _features(sc, o, mask)[:, ::step].reshape(-1, N_IN)
    y = np.stack([o["Pb"][0], o["Qb"][0]], axis=-1)[:, ::step].reshape(-1, 2) / P["S_max"]
    R = SPEC.R
    act = mask > 0
    rng = np.random.default_rng(seed)
    cent, lab = kmeans2(x[:, act], R, seed=rng, minit="++")
    c = np.full((R, N_IN), 0.5); a = np.ones((R, N_IN)); b = np.full((R, N_IN), 2.0)
    c[:, act] = cent
    for r in range(R):
        sd = x[lab == r][:, act].std(axis=0) if np.any(lab == r) else np.full(act.sum(), 0.2)
        a[r, act] = 1.5 * sd
    c = np.clip(c, -0.2, 1.2); a = np.clip(a, 0.05, 1.0)
    # normalised firing strengths (same expression as the compiled kernel)
    z = np.abs((x[:, None, :] - c[None]) / a[None])
    mu = 1.0 / (1.0 + z ** (2.0 * b[None]))
    w = mu.prod(axis=-1)
    wn = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-300)
    xa = np.concatenate([np.ones((x.shape[0], 1)), x], axis=1)
    A = (wn[:, :, None] * xa[:, None, :]).reshape(x.shape[0], -1)
    p = np.zeros((2, R, N_IN + 1)); rmse = []
    for k in range(2):
        sol = lsq_linear(A, y[:, k], bounds=(-2.0, 2.0), lsmr_tol="auto", max_iter=500)
        p[k] = sol.x.reshape(R, N_IN + 1)
        rmse.append(float(np.sqrt(np.mean((A @ sol.x - y[:, k]) ** 2))))
    theta = np.r_[c.ravel(), a.ravel(), b.ravel(), p.ravel()]
    theta = np.clip(theta, SPEC.lo, SPEC.hi)
    return theta, dict(droop=name, droop_val=fsel, rmse_P=rmse[0], rmse_Q=rmse[1], n=x.shape[0])


def get(mask=(1, 1, 1, 1, 1)):
    """Cached theta0 for a mask."""
    key = "".join(str(int(v)) for v in mask)
    path = os.path.join(OUT, f"warm_theta_{key}.npy")
    if not os.path.exists(path):
        theta, info = build(mask)
        np.save(path, theta)
    return np.load(path)


def init_population(theta0, n, seed, lo, hi, frac_near=0.5, scale=0.02):
    """Row 0 = theta0; then perturbed copies (std = scale x range); the rest uniform."""
    rng = np.random.default_rng(10_000 + seed)
    k = int(round(frac_near * n))
    X = lo + rng.random((n, lo.size)) * (hi - lo)
    X[0] = theta0
    X[1:k] = np.clip(theta0 + rng.normal(0, scale, (k - 1, lo.size)) * (hi - lo), lo, hi)
    return X
