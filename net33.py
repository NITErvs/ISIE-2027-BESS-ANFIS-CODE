"""IEEE 33-bus radial feeder (Baran & Wu, 1989) as used by pandapower's case33bw.

Per unit on S_base = 1 MVA and V_base = 12.66 kV (so MW and Mvar are pu).
Exact AC power flow by backward/forward sweep (BFS), compiled with numba.
The BESS is connected at bus index PCC = 17 (bus 18 in the 1-based numbering
of the original paper).

Arrays (module-level, read-only):
  NB            number of buses (33); bus 0 is the slack (substation)
  PARENT[b]     upstream bus of b (PARENT[0] = -1)
  ORDER         buses in topological order from the root (ORDER[0] = 0)
  RL[b], XL[b]  series impedance of the branch PARENT[b] -> b (pu)
  P0[b], Q0[b]  nominal load at bus b (pu), total 3.715 MW + 2.300 Mvar
  LW[b]         load weight P0[b] / sum(P0) (sums to 1; LW[0] = 0)
"""
import os
import numpy as np
from numba import njit

PCC = 17
V_SLACK = 1.03
_HERE = os.path.dirname(os.path.abspath(__file__))
_CACHE = os.path.join(_HERE, "net33_data.npz")


def _build():
    import pandapower.networks as pn
    net = pn.case33bw()
    nb = len(net.bus)
    zb = 12.66 ** 2 / 1.0
    parent = -np.ones(nb, np.int64)
    R = np.zeros(nb); X = np.zeros(nb)
    for _, l in net.line.iterrows():
        if not l.in_service:          # the five tie switches are open in case33bw
            continue
        a, b = int(l.from_bus), int(l.to_bus)
        parent[b] = a
        R[b] = l.r_ohm_per_km * l.length_km / zb
        X[b] = l.x_ohm_per_km * l.length_km / zb
    order = [0]; i = 0
    while i < len(order):
        order.extend(int(c) for c in np.flatnonzero(parent == order[i]))
        i += 1
    P0 = np.zeros(nb); Q0 = np.zeros(nb)
    for _, ld in net.load.iterrows():
        P0[int(ld.bus)] += ld.p_mw; Q0[int(ld.bus)] += ld.q_mvar
    np.savez(_CACHE, parent=parent, order=np.array(order, np.int64), R=R, X=X, P0=P0, Q0=Q0)


if not os.path.exists(_CACHE):
    _build()
_d = np.load(_CACHE)
PARENT = _d["parent"]; ORDER = _d["order"]; RL = _d["R"]; XL = _d["X"]
P0 = _d["P0"]; Q0 = _d["Q0"]
NB = P0.size
LW = P0 / P0.sum()
assert ORDER.size == NB and PARENT[0] == -1


@njit(cache=True)
def bfs(Pl, Ql, V, J, parent, order, R, X, tol, itmax):
    """Backward/forward sweep. Pl, Ql: net load at each bus (pu, injections are
    negative loads). V: complex voltages, warm start in, solution out (V[0] is the
    slack and is not changed). J: work array, branch currents out (J[b] flows from
    parent[b] into b). Returns the number of iterations (itmax if not converged)."""
    n = Pl.shape[0]
    for it in range(itmax):
        for k in range(n):
            J[k] = np.conj(complex(Pl[k], Ql[k]) / V[k])
        for kk in range(n - 1, 0, -1):
            b = order[kk]
            J[parent[b]] += J[b]
        dv = 0.0
        for kk in range(1, n):
            b = order[kk]
            vn = V[parent[b]] - complex(R[b], X[b]) * J[b]
            d = abs(vn - V[b])
            if d > dv:
                dv = d
            V[b] = vn
        if dv < tol:
            return it + 1
    return itmax


@njit(cache=True)
def branch_losses(J, R):
    s = 0.0
    for b in range(1, J.shape[0]):
        s += R[b] * (J[b].real * J[b].real + J[b].imag * J[b].imag)
    return s


@njit(cache=True)
def _solve(mult, pinj, qinj, P0, Q0, parent, order, R, X, vs, pcc, tol):
    n = P0.shape[0]
    V = np.full(n, vs + 0j); J = np.zeros(n, np.complex128)
    Pl = P0 * mult; Ql = Q0 * mult
    Pl[pcc] -= pinj; Ql[pcc] -= qinj
    it = bfs(Pl, Ql, V, J, parent, order, R, X, tol, 100)
    return np.abs(V), branch_losses(J, R), it


def solve(mult, pinj=0.0, qinj=0.0, vs=V_SLACK, tol=1e-12):
    """Exact AC solution for one load multiplier and one BESS injection at the
    PCC (positive = injection into the grid). Returns (|V| per bus, losses pu, iterations)."""
    return _solve(float(mult), float(pinj), float(qinj), P0, Q0, PARENT, ORDER, RL, XL,
                  float(vs), PCC, float(tol))


def linearize(mult, vs=V_SLACK, h=0.05):
    """Taylor data of |V| (all buses) and feeder losses in the BESS injection
    (pinj, qinj) around zero injection, by central finite differences on the exact
    AC solution. Returns dict with V0 (NB,), dVdP, dVdQ (NB,), and the loss
    expansion L0, Lp, Lq, Lpp, Lqq, Lpq (scalars). Used by the MPC baselines."""
    F = {}
    for i in (-1, 0, 1):
        for j in (-1, 0, 1):
            F[(i, j)] = solve(mult, i * h, j * h, vs)[:2]
    V0, L0 = F[(0, 0)]
    out = dict(V0=V0, L0=L0)
    out["dVdP"] = (F[(1, 0)][0] - F[(-1, 0)][0]) / (2 * h)
    out["dVdQ"] = (F[(0, 1)][0] - F[(0, -1)][0]) / (2 * h)
    out["Lp"] = (F[(1, 0)][1] - F[(-1, 0)][1]) / (2 * h)
    out["Lq"] = (F[(0, 1)][1] - F[(0, -1)][1]) / (2 * h)
    out["Lpp"] = (F[(1, 0)][1] - 2 * L0 + F[(-1, 0)][1]) / h ** 2
    out["Lqq"] = (F[(0, 1)][1] - 2 * L0 + F[(0, -1)][1]) / h ** 2
    out["Lpq"] = (F[(1, 1)][1] - F[(1, -1)][1] - F[(-1, 1)][1] + F[(-1, -1)][1]) / (4 * h * h)
    return out
