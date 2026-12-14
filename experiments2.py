"""Resumable job runner for the R2 study. Jobs live in queue.json (re-read after every
job, so jobs can be added or released while it runs). A job is skipped when its output
file exists. Job types:
  train  {tag, alg (MPA | PSO | rule), seed, cost_mode, mask, budget, resume?}
  droop  {seed, budget, variant?}  -> droop_tune.run (Naxos); variant "soc" (R3, D37) -> droopsoc_s*.npz
  mpc    {}                        -> run_mpc.main (Paros)
Jobs with "hold": true are skipped until released. Log: results/progress.log
"""
import json, os, pickle, sys, time
import numpy as np
import model2 as m2
import sim3
import optim2
from anfis import ANFISSpec

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results")
QUEUE = os.path.join(HERE, "queue.json")
POP = 30
os.makedirs(OUT, exist_ok=True)


def log(msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + "  " + msg
    print(line, flush=True)
    with open(os.path.join(OUT, "progress.log"), "a") as f:
        f.write(line + "\n")


def out_path(job):
    if job["type"] == "train":
        return os.path.join(OUT, f"{job['tag']}_{job['alg']}_s{job['seed']}.npz")
    if job["type"] == "droop":
        name = job.get("tag") or ("droopsoc" if job.get("variant") == "soc" else "droop")   # R7: tagged droop runs
        return os.path.join(OUT, f"{name}_s{job['seed']}.npz")
    if job["type"] == "mpc":
        return os.path.join(OUT, "mpc_done.flag")
    raise ValueError(job)


def rule_alg():
    """D21/D29: the variant (MPA, PSO or PSO with informed start) with the lowest median
    validation cost over its ten seeds."""
    p = os.path.join(OUT, "ablation_alg.json")
    if os.path.exists(p):
        return json.load(open(p))["alg"]
    med = {}
    for a, tag in (("MPA", "main"), ("PSO", "main"), ("PSO-warm", "warm")):
        aa = "PSO" if a == "PSO-warm" else a
        f = [float(np.load(os.path.join(OUT, f"{tag}_{aa}_s{s}.npz"))["fsel"]) for s in range(1, 11)]
        med[a] = float(np.median(f))
    alg = min(med, key=med.get)
    json.dump(dict(alg=alg, median_validation_cost=med), open(p, "w"), indent=1)
    log(f"ablation algorithm by rule D21: {alg} {med}")
    return alg


_DATA = {}


def data():
    if not _DATA:
        _DATA["tr"] = m2.train_set(); _DATA["va"] = m2.val_set()
        sim3.baseline_losses(_DATA["tr"]); sim3.baseline_losses(_DATA["va"])
        _DATA["spec"] = ANFISSpec(R=12)
    return _DATA


def run_train(job):
    d = data(); spec = d["spec"]
    alg = rule_alg() if job["alg"] == "rule" else job["alg"]
    mask = np.asarray(job.get("mask", [1, 1, 1, 1, 1]), float)
    init = None
    if alg == "PSO-warm" or job.get("init") == "warm":
        import warmstart
        alg = "PSO"
        init = warmstart.init_population(warmstart.get(mask), job.get("pop", POP), job["seed"], spec.lo, spec.hi)
    cm = job.get("cost_mode", "tlw_mrl")
    ao = float(job.get("alpha_out", 1.0))     # R4: filter in the loop for training and validation
    gk = dict(gain_cap=job.get("gain_cap", 0.0), w_gain=job.get("w_gain", 0.0))   # R7: loop-gain penalty (off by default)
    fit = sim3.fitness_fn(spec, d["tr"], cm, mask, alpha_out=ao, **gk)
    val = sim3.fitness_fn(spec, d["va"], cm, mask, alpha_out=ao, **gk)
    t0 = time.time()
    state = None
    if job.get("resume"):
        sp = os.path.join(OUT, f"state_{job['resume']}_PSO_s{job['seed']}.pkl")
        state = pickle.load(open(sp, "rb"))
    ck = os.path.join(OUT, f"ckpt_{job['tag']}_{job['alg']}_s{job['seed']}.pkl")
    if alg == "MPA":
        r = optim2.mpa(fit, spec.lo, spec.hi, n=POP, budget=job["budget"], seed=job["seed"], val=val, ckpt_path=ck)
    else:
        r = optim2.pso(fit, spec.lo, spec.hi, n=job.get("pop", POP), budget=job["budget"], seed=job["seed"], val=val,
                       state=state, ckpt_path=ck, init=init, vfrac=job.get("vfrac", 0.2))   # R7: pop, vfrac
        pickle.dump(r["state"], open(os.path.join(OUT, f"state_{job['tag']}_PSO_s{job['seed']}.pkl"), "wb"))
    el = time.time() - t0
    np.savez(out_path(dict(job, alg=job["alg"])), sel=r["sel"], best=r["best"], fbest=r["fbest"],
             fsel=r["fsel"], hist=r["hist"], val_hist=r["val_hist"], time=el, cost_mode=cm,
             mask=mask, budget=job["budget"], alg_used=alg + ("-warm" if init is not None else ""))
    if os.path.exists(ck):
        os.remove(ck)
    log(f"{job['tag']} {alg} seed {job['seed']}: train J {r['fbest']:.4f}, selected val J {r['fsel']:.4f}, {el:.0f} s")


def main():
    while True:
        jobs = json.load(open(QUEUE))
        todo = [j for j in jobs if not j.get("hold") and not os.path.exists(out_path(j))]
        if not todo:
            held = [j for j in jobs if j.get("hold") and not os.path.exists(out_path(j))]
            if held:
                time.sleep(30)              # wait for held jobs to be released
                continue
            log("queue finished")
            return
        job = todo[0]
        try:
            if job["type"] == "train":
                run_train(job)
            elif job["type"] == "droop":
                sys.path.insert(0, HERE)
                import droop_tune
                droop_tune.run(job["seed"], job.get("budget", 3000), variant=job.get("variant", "base"), name=job.get("tag"))
                log(f"droop ({job.get('variant', 'base')}) seed {job['seed']} done")
            elif job["type"] == "mpc":
                import run_mpc
                run_mpc.main()
                open(out_path(job), "w").write("ok")
                log("mpc baselines done")
        except Exception as e:                     # keep going; the job stays undone
            log(f"ERROR in {job}: {e!r}")
            j2 = json.load(open(QUEUE))
            for jj in j2:
                if jj == job:
                    jj["hold"] = True; jj["error"] = repr(e)
            json.dump(j2, open(QUEUE, "w"), indent=1)


if __name__ == "__main__":
    main()
