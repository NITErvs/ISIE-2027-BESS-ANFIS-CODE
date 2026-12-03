"""Runs both MPC comparators on the 48 test scenarios (called by experiments2: job "mpc").

Outputs (results/):
  mpc_oracle.npz, mpc_rh.npz : P, Q (S, T) raw set-points; J, JV, Jd, Jf, JE, cost, closs,
      delta, res (simulator result array, (S, NRES)) from sim3.evaluate("schedule", ...,
      rec=True); per-scenario solution times; delta_ref; voltage prediction errors; J_none.
  mpc_cache/  : one pickle per scenario and method (resumable).
Resolution: oracle at 1 min (one solve ~2 s), receding horizon at 5 min, replanning every 15 min.
The receding-horizon delta_ref (and the C-rate / cell-temperature offset of the surrogate) is a
global value calibrated with the oracle fixed point on training days (no test information).
"""
import os, pickle, time, warnings
import numpy as np
import model2 as m2
import sim3
import mpc

HERE = os.path.dirname(os.path.abspath(__file__))


def _log(out_dir, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + "  [mpc] " + msg
    print(line, flush=True)
    with open(os.path.join(out_dir, "progress.log"), "a") as f:
        f.write(line + "\n")


def _cached(path, fn):
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    r = fn()
    pickle.dump(r, open(path, "wb"))
    return r


def calibrate_rh(tr, n_cal=8, n=1, cost_mode="tlw_mrl"):
    """Oracle fixed point on n_cal training days (half normal, half hot): medians of
    delta_ref, C-rate and offset of the cell temperature over the ambient-driven part."""
    hot = np.flatnonzero(tr["hot"]); nor = np.flatnonzero(~np.asarray(tr["hot"], bool))
    idx = list(nor[:(n_cal + 1) // 2]) + list(hot[:n_cal // 2])
    d, C, dT = [], [], []
    for j in idx:
        o = mpc.oracle(tr, j, n=n, cost_mode=cost_mode)
        d.append(o["delta"]); C.append(o["C"])
        dT.append(o["Tk"] - mpc._Tk_guess(tr["Tamb"][j], 0.0))
    return dict(delta=float(np.median(d)), C=float(np.median(C)), dT=float(np.median(dT)),
                idx=np.array(idx), deltas=np.array(d))


def _oracle_one(sc, j, n, cost_mode):
    try:
        o = mpc.oracle(sc, j, n=n, cost_mode=cost_mode)
        H = o["hist"]
        return dict(P=o["P"], Q=o["Q"], delta=o["delta"], time=o["time"], n_solves=o["n_solves"],
                    best_it=o["best_it"], e_all=o["e_all"], e_viol=o["e_viol"], Tcmax=o["Tcmax"],
                    delta_hist=np.array([h["delta"] for h in H]), J_hist=np.array([h["J"] for h in H]),
                    sur_hist=np.array([h["cost_sur"] for h in H]), rf_hist=np.array([h["cost_rf"] for h in H]),
                    fail=0)
    except Exception as e:                       # zero program, flagged
        return dict(P=np.zeros(mpc.T), Q=np.zeros(mpc.T), delta=np.nan, time=np.nan, n_solves=0,
                    best_it=-1, e_all=np.nan, e_viol=np.nan, Tcmax=np.nan, delta_hist=np.array([]),
                    J_hist=np.array([]), sur_hist=np.array([]), rf_hist=np.array([]), fail=1, err=repr(e))


def _pad(rows):
    L = max([len(r) for r in rows] + [1])
    out = np.full((len(rows), L), np.nan)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    return out


def _save(path, sc, recs, extra, cost_mode):
    Pm = np.array([r["P"] for r in recs]); Qm = np.array([r["Q"] for r in recs])
    ev = sim3.evaluate("schedule", sc, sched=(Pm, Qm), cost_mode=cost_mode, rec=True)
    none = sim3.evaluate("none", sc, cost_mode=cost_mode)
    d = dict(P=Pm, Q=Qm, SOH=sc["SOH"], hot=sc["hot"], J_none=none["J"][0], JV_none=none["JV"][0])
    for k in ("J", "JV", "Jd", "Jf", "JE", "cost", "closs", "delta"):
        d[k] = ev[k][0]
    d["res"] = ev["res"][0]
    d["Vpcc"] = ev["V"][0]; d["SOC"] = ev["SOC"][0]; d["Pb"] = ev["Pb"][0]; d["Qb"] = ev["Qb"][0]
    d.update(extra)
    np.savez(path, **d)
    return ev


def main(idx=None, out_dir=None, n_oracle=1, n_rh=5, replan=15, n_cal=8, cost_mode="tlw_mrl"):
    warnings.filterwarnings("ignore", message="Solution may be inaccurate")
    out_dir = out_dir or os.path.join(HERE, "results")
    cache = os.path.join(out_dir, "mpc_cache")
    os.makedirs(cache, exist_ok=True)
    te = m2.test_set()
    if idx is not None:
        te = {k: v[np.asarray(idx)] for k, v in te.items()}
    sim3.baseline_losses(te)
    S_ = te["mult"].shape[0]
    mpc.grid()
    # ---- 1. oracle
    t0 = time.time()
    orc = []
    for j in range(S_):
        orc.append(_cached(os.path.join(cache, f"oracle_n{n_oracle}_{j}.pkl"),
                           lambda: _oracle_one(te, j, n_oracle, cost_mode)))
        if (j + 1) % 8 == 0 or j == S_ - 1:
            _log(out_dir, f"oracle {j + 1}/{S_} ({time.time() - t0:.0f} s)")
    ev = _save(os.path.join(out_dir, "mpc_oracle.npz"), te, orc, dict(
        delta_ref=np.array([r["delta"] for r in orc]), time=np.array([r["time"] for r in orc]),
        n_solves=np.array([r["n_solves"] for r in orc]), best_it=np.array([r["best_it"] for r in orc]),
        verr_max=np.array([r["e_all"] for r in orc]), verr_viol=np.array([r["e_viol"] for r in orc]),
        Tc_max=np.array([r["Tcmax"] for r in orc]), fail=np.array([r["fail"] for r in orc]),
        delta_hist=_pad([r["delta_hist"] for r in orc]), J_hist=_pad([r["J_hist"] for r in orc]),
        sur_hist=_pad([r["sur_hist"] for r in orc]), rf_hist=_pad([r["rf_hist"] for r in orc]),
        resolution_min=n_oracle, cost_mode=cost_mode), cost_mode)
    _log(out_dir, f"oracle done: mean J {ev['J'].mean():.3f}, max Jf {ev['Jf'].max():.2e}, "
                  f"fails {sum(r['fail'] for r in orc)}")
    # ---- 2. receding horizon
    tr = m2.train_set()
    clim = mpc.climatology(tr)
    cal = _cached(os.path.join(cache, f"rh_calibration_{n_cal}.pkl"), lambda: calibrate_rh(tr, n_cal, cost_mode=cost_mode))
    _log(out_dir, f"RH calibration on training days: delta_ref {cal['delta']:.3f}, C {cal['C']:.3f}, dT {cal['dT']:.2f} K")
    t0 = time.time()
    rh = []
    for j in range(S_):
        def f():
            r = mpc.receding(te, j, clim, cal["delta"], C=cal["C"], dT=cal["dT"], n=n_rh, replan=replan,
                             cost_mode=cost_mode)
            r.pop("times_all", None)
            return r
        rh.append(_cached(os.path.join(cache, f"rh_n{n_rh}_r{replan}_{j}.pkl"), f))
        if (j + 1) % 8 == 0 or j == S_ - 1:
            _log(out_dir, f"RH {j + 1}/{S_} ({time.time() - t0:.0f} s)")
    # prediction error of the PCC voltage at each replanning instant (first knot = applied minute)
    Pm = np.array([r["P"] for r in rh]); Qm = np.array([r["Q"] for r in rh])
    ev0 = sim3.evaluate("schedule", te, sched=(Pm, Qm), cost_mode=cost_mode, rec=True)
    verr = np.array([np.max(np.abs(r["Vpred_first"][:, 1] - ev0["V"][0, j, r["Vpred_first"][:, 0].astype(int)]))
                     if len(r["Vpred_first"]) else np.nan for j, r in enumerate(rh)])
    ev = _save(os.path.join(out_dir, "mpc_rh.npz"), te, rh, dict(
        delta_ref=np.full(S_, cal["delta"]), time=np.array([r["time"] for r in rh]),
        n_solves=np.array([r["n_solves"] for r in rh]), n_fail=np.array([r["n_fail"] for r in rh]),
        n_inacc=np.array([r["n_inacc"] for r in rh]),
        solve_times=_pad([r["times"] for r in rh]), verr_max=verr,
        cal_idx=cal["idx"], cal_deltas=cal["deltas"], cal_C=cal["C"], cal_dT=cal["dT"],
        resolution_min=n_rh, replan_min=replan, cost_mode=cost_mode), cost_mode)
    _log(out_dir, f"RH done: mean J {ev['J'].mean():.3f}, max Jf {ev['Jf'].max():.2e}, "
                  f"failed solves {sum(r['n_fail'] for r in rh)}")


if __name__ == "__main__":
    main()
