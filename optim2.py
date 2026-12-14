"""Marine Predators Algorithm (Faramarzi et al., 2020) and PSO with a fixed budget of
training evaluations, plus (R2) selection of the reported policy on a validation set
(decision D19) and, for PSO, an exact checkpoint/resume of the search state.

Both return a dict:
  best, fbest          best training solution and its training cost
  hist                 (evaluations, best training cost) per iteration
  sel, fsel            policy with the lowest validation cost among the elites checked
  val_hist             (evaluations, validation cost of the current elite)
  state                (PSO only) everything needed to continue the run
Validation evaluations are not counted in the budget.
"""
import numpy as np
from math import gamma, sin, pi


def levy(rng, shape, beta=1.5):
    sigma = (gamma(1 + beta) * sin(pi * beta / 2) /
             (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    u = rng.normal(0, sigma, shape)
    v = rng.normal(0, 1, shape)
    return 0.05 * u / np.abs(v) ** (1 / beta)


import os, pickle


def _save(path, st):
    if path:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(st, f)
        os.replace(tmp, path)


def _load(path):
    if path and os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    return None


class _Stop(Exception):
    pass


class _Val:
    def __init__(self, val, every):
        self.val, self.every = val, every
        self.sel, self.fsel, self.hist, self.last = None, np.inf, [], None

    def check(self, it, evals, best, force=False):
        if self.val is None:
            return
        if not force and it % self.every != 0:
            return
        if self.last is not None and np.array_equal(self.last, best):
            fv = self.hist[-1][1]                     # same elite, same validation cost
        else:
            fv = float(self.val(best[None, :])[0])
        self.last = best.copy()
        self.hist.append((evals, fv))
        if fv < self.fsel:
            self.sel, self.fsel = best.copy(), fv


def mpa(fit, lo, hi, n=30, budget=3000, seed=0, P_=0.5, FADs=0.2, log=None, val=None, val_every=10,
        ckpt_path=None, ckpt_every=10, _stop_it=None):
    D = lo.size
    V = _Val(val, val_every)
    Max = max(1, budget // (2 * n))           # two evaluations per iteration
    ck = _load(ckpt_path)
    if ck is None:
        rng = np.random.default_rng(seed)
        prey = lo + rng.random((n, D)) * (hi - lo)
        fprey = fit(prey); evals = n
        best_i = np.argmin(fprey); best, fbest = prey[best_i].copy(), fprey[best_i]
        old, fold = prey.copy(), fprey.copy()
        hist = [(evals, fbest)]
        V.check(0, evals, best)
        it = 0
    else:                                     # exact continuation after an interruption
        rng = np.random.default_rng(); rng.bit_generator.state = ck["rng"]
        prey, fprey, best, fbest, old, fold = ck["prey"], ck["fprey"], ck["best"], ck["fbest"], ck["old"], ck["fold"]
        evals, it, hist = ck["evals"], ck["it"], [tuple(h) for h in ck["hist"]]
        V.sel, V.fsel, V.hist, V.last = ck["sel"], ck["fsel"], [tuple(h) for h in ck["val_hist"]], ck["val_last"]
    while evals + 2 * n <= budget:
        CF = (1 - it / Max) ** (2 * it / Max)
        elite = np.tile(best, (n, 1))
        R = rng.random((n, D))
        if it < Max / 3:
            RB = rng.normal(size=(n, D))
            step = RB * (elite - RB * prey)
            prey = prey + P_ * R * step
        elif it < 2 * Max / 3:
            h = n // 2
            RL = levy(rng, (h, D))
            step = RL * (elite[:h] - RL * prey[:h])
            prey[:h] = prey[:h] + P_ * R[:h] * step
            RB = rng.normal(size=(n - h, D))
            step = RB * (RB * elite[h:] - prey[h:])
            prey[h:] = elite[h:] + P_ * CF * step
        else:
            RL = levy(rng, (n, D))
            step = RL * (RL * elite - prey)
            prey = elite + P_ * CF * step
        prey = np.clip(prey, lo, hi)
        fprey = fit(prey); evals += n
        better = fold < fprey
        prey[better] = old[better]; fprey[better] = fold[better]
        i = np.argmin(fprey)
        if fprey[i] < fbest:
            best, fbest = prey[i].copy(), fprey[i]
        old, fold = prey.copy(), fprey.copy()
        if rng.random() < FADs:
            U = rng.random((n, D)) < FADs
            prey = prey + CF * ((lo + rng.random((n, D)) * (hi - lo)) * U)
        else:
            r = rng.random()
            prey = prey + (FADs * (1 - r) + r) * (prey[rng.permutation(n)] - prey[rng.permutation(n)])
        prey = np.clip(prey, lo, hi)
        fprey = fit(prey); evals += n
        better = fold < fprey
        prey[better] = old[better]; fprey[better] = fold[better]
        i = np.argmin(fprey)
        if fprey[i] < fbest:
            best, fbest = prey[i].copy(), fprey[i]
        old, fold = prey.copy(), fprey.copy()
        it += 1
        hist.append((evals, fbest))
        V.check(it, evals, best)
        if log:
            log(it, evals, fbest)
        if ckpt_path and it % ckpt_every == 0:
            _save(ckpt_path, dict(rng=rng.bit_generator.state, prey=prey, fprey=fprey, best=best, fbest=fbest,
                                  old=old, fold=fold, evals=evals, it=it, hist=np.array(hist), sel=V.sel,
                                  fsel=V.fsel, val_hist=list(V.hist), val_last=V.last))
        if _stop_it is not None and it >= _stop_it:
            raise _Stop()
    V.check(it, evals, best, force=True)
    sel = V.sel if V.sel is not None else best
    return dict(best=best, fbest=fbest, hist=np.array(hist), sel=sel, fsel=V.fsel,
                val_hist=np.array(V.hist) if V.hist else np.zeros((0, 2)), state=None)


def pso(fit, lo, hi, n=30, budget=3000, seed=0, w=0.72, c1=1.49, c2=1.49, log=None,
        val=None, val_every=10, state=None, ckpt_path=None, ckpt_every=10, _stop_it=None, init=None, vfrac=0.2):
    D = lo.size
    V = _Val(val, val_every)
    vmax = vfrac * (hi - lo)                  # R7: velocity limit as a fraction of the range (default 20 %)
    ck = _load(ckpt_path)
    if ck is not None:
        state = ck
    if state is None:
        rng = np.random.default_rng(seed)
        x = lo + rng.random((n, D)) * (hi - lo)
        if init is not None:                    # informed start (D29): given initial population
            x = np.clip(np.asarray(init, float).copy(), lo, hi)
        v = rng.uniform(-1, 1, (n, D)) * vmax
        fx = fit(x); evals = n
        pb, fpb = x.copy(), fx.copy()
        g = np.argmin(fpb); gb, fgb = pb[g].copy(), fpb[g]
        hist = [(evals, fgb)]
        it = 0
        V.check(0, evals, gb)
    else:                                   # exact continuation of a saved run
        rng = np.random.default_rng()
        rng.bit_generator.state = state["rng"]
        x, v, pb, fpb, gb, fgb = (state[k].copy() if isinstance(state[k], np.ndarray) else state[k]
                                  for k in ("x", "v", "pb", "fpb", "gb", "fgb"))
        evals, it = state["evals"], state["it"]
        hist = [tuple(h) for h in state["hist"]]
        V.sel, V.fsel = state["sel"].copy(), state["fsel"]
        V.hist = [tuple(h) for h in state["val_hist"]]
        V.last = state["val_last"].copy() if state["val_last"] is not None else None
    while evals + n <= budget:
        r1, r2 = rng.random((n, D)), rng.random((n, D))
        v = np.clip(w * v + c1 * r1 * (pb - x) + c2 * r2 * (gb - x), -vmax, vmax)
        x = np.clip(x + v, lo, hi)
        fx = fit(x); evals += n
        imp = fx < fpb
        pb[imp], fpb[imp] = x[imp], fx[imp]
        g = np.argmin(fpb)
        if fpb[g] < fgb:
            gb, fgb = pb[g].copy(), fpb[g]
        it += 1
        hist.append((evals, fgb))
        V.check(it, evals, gb)
        if log:
            log(it, evals, fgb)
        if ckpt_path and it % ckpt_every == 0:
            _save(ckpt_path, dict(rng=rng.bit_generator.state, x=x, v=v, pb=pb, fpb=fpb, gb=gb, fgb=fgb,
                                  evals=evals, it=it, hist=np.array(hist), sel=V.sel, fsel=V.fsel,
                                  val_hist=np.array(V.hist) if V.hist else np.zeros((0, 2)), val_last=V.last))
        if _stop_it is not None and it >= _stop_it:
            raise _Stop()
    # final check, without disturbing an exact continuation (the check is recorded
    # in the history only if it adds a new elite)
    V.check(it, evals, gb, force=True)
    sel = V.sel if V.sel is not None else gb
    st = dict(rng=rng.bit_generator.state, x=x, v=v, pb=pb, fpb=fpb, gb=gb, fgb=fgb,
              evals=evals, it=it, hist=np.array(hist), sel=sel, fsel=V.fsel,
              val_hist=np.array(V.hist) if V.hist else np.zeros((0, 2)), val_last=V.last)
    return dict(best=gb, fbest=fgb, hist=np.array(hist), sel=sel, fsel=V.fsel,
                val_hist=st["val_hist"], state=st)
