"""Tuned (PSO-optimised) volt-var / volt-watt droop: the fair comparator for the ANFIS.
Same cost (tlw_mrl), same training/validation sets, same PSO and same evaluation budget as
the ANFIS-PSO runs. Parameters: fastsim2.DP_NAMES. Called by experiments2 as run(seed, budget)."""
import os, time
import numpy as np
import fastsim2 as fs
import model2 as m2
import sim3
import optim2

HERE = os.path.dirname(os.path.abspath(__file__))
#            Vq1   wq    qfrac Vd1   wd    pdfrac Vc0   wc     pcfrac alpha
LO = np.array([0.93, 0.01, 0.0, 0.92, 0.01, 0.0, 0.95, 0.005, 0.0, 0.05])
HI = np.array([1.02, 0.10, 1.0, 1.00, 0.10, 1.0, 1.03, 0.06, 1.0, 1.0])

assert LO.size == HI.size == len(fs.DP_NAMES) == np.asarray(fs.DP_STD).size
# R3 (D37): SOC-restoring variant, three more parameters: gain k_s, start hour h_r, voltage gate V_r
LO_SOC = np.r_[LO, 0.0, 12.0, 0.93]
HI_SOC = np.r_[HI, 1.0, 23.5, 1.02]
assert np.all(LO <= fs.DP_STD) and np.all(fs.DP_STD <= HI), "DP_STD outside the bounds"


def run(seed, budget=3000, out_dir=None, train=None, val=None, variant="base", name=None):
    out_dir = os.path.join(HERE, "results") if out_dir is None else out_dir
    os.makedirs(out_dir, exist_ok=True)
    train = m2.train_set() if train is None else train
    val = m2.val_set() if val is None else val
    fit = sim3.droop_fitness_fn(train, "tlw_mrl")
    fval = sim3.droop_fitness_fn(val, "tlw_mrl")
    t0 = time.time()
    lo, hi, name0 = (LO_SOC, HI_SOC, "droopsoc") if variant == "soc" else (LO, HI, "droop")
    name = name or name0                  # R7: tagged runs (e.g. a larger budget) keep their own files
    ck = os.path.join(out_dir, f"ckpt_{name}_s{seed}.pkl")
    r = optim2.pso(fit, lo, hi, n=30, budget=budget, seed=seed, val=fval, val_every=10, ckpt_path=ck)
    dt = time.time() - t0
    path = os.path.join(out_dir, f"{name}_s{seed}.npz")
    np.savez(path, sel=r["sel"], best=r["best"], fbest=r["fbest"], fsel=r["fsel"],
             hist=r["hist"], val_hist=r["val_hist"], time=dt, LO=lo, HI=hi, budget=budget, variant=variant)
    if os.path.exists(ck):
        os.remove(ck)
    return r
