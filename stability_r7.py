"""R7: visited-state loop gain G and filtered chatter of the 40k-evaluation ANFIS policies (same method as evaluate_r4b.py,
section 6). Writes results/stability_r7.json."""
import json, os
import numpy as np
import fastsim2 as fs, net33, sim3
from model2 import P
from evaluate_r3 import load_runs, eval_anfis, TE, OUT, SPEC, chatter

ALPHA_OUT = 0.34
lin = net33.linearize(1.0)
Sp, Sq = float(lin["dVdP"][net33.PCC]), float(lin["dVdQ"][net33.PCC])


def visited_gain(theta, mask, o_rec):
    c, a, b, p = sim3.unpack(SPEC, theta)
    V = o_rec["V"][0]; SOC = o_rec["SOC"][0]
    Sn, Tn = V.shape
    Vm = np.concatenate([np.full((Sn, 1), V[:, :1].mean()), V[:, :-1]], 1)
    X = np.stack([SOC, (Vm - 0.9) / 0.2, (TE["f"] - 59.5), (TE["Tamb"] - 20) / 20,
                  np.broadcast_to(((TE["SOH"] - 0.8) / 0.2)[:, None], (Sn, Tn))], -1).reshape(-1, 5)
    for i in range(5):
        if mask[i] == 0:
            X[:, i] = 0.5
    h = 1e-4
    Xp, Xm = X.copy(), X.copy(); Xp[:, 1] += h; Xm[:, 1] -= h
    yp = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xp])
    ym = np.array([fs.anfis_eval(c, a, b, p, 0, x, SPEC.R, 5) for x in Xm])
    dy = (yp - ym) / (2 * h) * P["S_max"] / 0.2
    return -(Sp * dy[:, 0] + Sq * dy[:, 1])


if __name__ == "__main__":
  out = {}
  for tag in ("warmf", "warmf40k"):
      per = []
      for r in sorted(load_runs(tag, "PSO"), key=lambda r: r["seed"]):
          o = eval_anfis(r["sel"], r["mask"], rec=True)
          G = visited_gain(r["sel"], r["mask"], o)
          per.append(dict(seed=r["seed"], max=float(G.max()), frac_gt1=float((G > 1).mean()), frac_gt_lim=float((G > 2 / ALPHA_OUT - 1).mean()),
                          chatter_filtered=chatter(o["Qb"][0])))
      out[tag] = per
      print(tag, "max G", [round(q["max"], 2) for q in per], "frac>1", [round(q["frac_gt1"], 2) for q in per],
            "frac>lim", [round(q["frac_gt_lim"], 4) for q in per], "chatter", [round(q["chatter_filtered"], 4) for q in per], flush=True)
  json.dump(out, open(os.path.join(OUT, "stability_r7.json"), "w"), indent=1)
