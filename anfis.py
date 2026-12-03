"""First-order Sugeno ANFIS (5 layers), vectorised forward pass.
Rules are 'scatter' rules (one bell MF per input per rule, as produced by
clustering), so D = 3*n*R + m*R*(n+1)."""
import numpy as np

N_IN, N_OUT = 5, 2


class ANFISSpec:
    def __init__(self, R=12):
        self.R = R
        n = N_IN
        self.sizes = dict(c=R * n, a=R * n, b=R * n, p=N_OUT * R * (n + 1))
        self.D = sum(self.sizes.values())
        lo = np.r_[np.full(R * n, -0.2), np.full(R * n, 0.05), np.full(R * n, 1.0), np.full(self.sizes["p"], -2.0)]
        hi = np.r_[np.full(R * n, 1.2), np.full(R * n, 1.0), np.full(R * n, 4.0), np.full(self.sizes["p"], 2.0)]
        self.lo, self.hi = lo, hi

    def unpack(self, theta):
        """theta: (M, D) -> c,a,b: (M,R,n); p: (M,2,R,n+1)"""
        M = theta.shape[0]
        R, n = self.R, N_IN
        i = 0
        c = theta[:, i:i + R * n].reshape(M, R, n); i += R * n
        a = theta[:, i:i + R * n].reshape(M, R, n); i += R * n
        b = theta[:, i:i + R * n].reshape(M, R, n); i += R * n
        p = theta[:, i:].reshape(M, N_OUT, R, n + 1)
        return c, a, b, p


def normalise_inputs(SOC, V, f, Tamb, SOH):
    """Map physical inputs to roughly [0,1]."""
    return np.stack([
        SOC,
        (V - 0.90) / 0.20,
        (f - 59.5) / 1.0,
        (Tamb - 20.0) / 20.0,
        (SOH - 0.80) / 0.20,
    ], axis=-1)


def forward(params, x):
    """params from unpack; x: (M,S,n). Returns y: (M,S,2) in pu of S_max."""
    c, a, b, p = params
    # Layer 1: generalised bell MFs  -> (M,S,R,n)
    z = (x[:, :, None, :] - c[:, None, :, :]) / a[:, None, :, :]
    mu = 1.0 / (1.0 + np.abs(z) ** (2.0 * b[:, None, :, :]))
    # Layer 2: product t-norm -> (M,S,R)
    w = np.prod(mu, axis=-1)
    # Layer 3: normalisation
    wn = w / (w.sum(axis=-1, keepdims=True) + 1e-12)
    # Layer 4: linear consequents -> (M,S,2,R)
    xa = np.concatenate([np.ones(x.shape[:-1] + (1,)), x], axis=-1)  # (M,S,n+1)
    lin = np.einsum("mkrj,msj->mskr", p, xa)
    # Layer 5: weighted sum
    return np.einsum("msr,mskr->msk", wn, lin)
