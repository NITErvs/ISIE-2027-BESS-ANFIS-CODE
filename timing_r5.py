"""R5 (FolioReview Rev4, Q4 and Q6): cost of one fitness evaluation, with and without the output filter in the loop.
One evaluation = one candidate ANFIS simulated over the 80 training days (1-min steps, exact AC sweep), as in training.
The candidate is the selected R4 policy of seed 1 (warmf); the timing does not depend on the values much.
The two settings are timed in alternation (30 pairs). Writes results/timing_r5.json."""
import json, os, platform, time
import numpy as np
import model2 as m2
import sim3
from anfis import ANFISSpec

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "results")
spec = ANFISSpec(R=12)
tr = m2.train_set()
th = np.load(os.path.join(OUT, "warmf_PSO_s1.npz"))["sel"][None, :]
REP = 30
fits = {"without filter": sim3.fitness_fn(spec, tr, alpha_out=1.0), "with filter (alpha 0.34)": sim3.fitness_fn(spec, tr, alpha_out=0.34)}
for f in fits.values():
    f(th); f(th)                              # compile and warm up
ts = {k: [] for k in fits}
for _ in range(REP):                          # interleaved, so that drifts of the machine hit both alike
    for k, f in fits.items():
        t0 = time.perf_counter(); f(th); ts[k].append(time.perf_counter() - t0)
res = {k: dict(median_s=float(np.median(v)), min_s=float(np.min(v)), q1_s=float(np.percentile(v, 25)),
               q3_s=float(np.percentile(v, 75)), reps=REP) for k, v in ts.items()}
ratio = np.array(ts["with filter (alpha 0.34)"]) / np.array(ts["without filter"])
out = dict(fitness=res, overhead_pct_median_of_pairs=float(100 * (np.median(ratio) - 1)),
           overhead_pct_of_minima=float(100 * (res["with filter (alpha 0.34)"]["min_s"] / res["without filter"]["min_s"] - 1)),
           steps_per_evaluation=int(tr["mult"].shape[0] * tr["mult"].shape[1]), branches=32, machine=dict(cpu=platform.processor() or platform.machine(), cores=os.cpu_count(),
                                     python=platform.python_version()))
json.dump(out, open(os.path.join(OUT, "timing_r5.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
