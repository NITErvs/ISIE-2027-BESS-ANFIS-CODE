# Degradation-aware neuro-fuzzy voltage support by battery storage — code and results

Code, trained policies and result files for the paper *Degradation-Aware Neuro-Fuzzy Voltage
Support by Battery Storage on Weak Radial Feeders with a Bounded-Lifetime Cost and a Layered
Fail-Safe* (submitted to IEEE ISIE 2027). Everything in the paper's tables and figures can be
regenerated from this repository.

## What is modelled

* **Feeder.** IEEE 33-bus radial system (Baran & Wu, 1989; pandapower `case33bw`) in per unit on
  1 MVA / 12.66 kV, substation at 1.03 pu, battery at bus 18. Exact AC power flow by
  backward/forward sweep (numba), tolerance 1e-6 pu; it matches pandapower to 1e-8 pu
  (`tests/test_core.py`).
* **Battery.** 0.5 MVA / 2 MWh, efficiency 0.98, converter losses `0.01 S + 0.01 S^2/S_max`
  drawn from the grid, SOC window [0.1, 0.9], ramp limits, a cell-temperature model and
  rainflow/Miner cycle damage with LFP constants from Omar et al. (2014).
* **Degradation cost.** Remaining-value cost on a Topp-Leone Weibull retirement law with bounded
  support, `w(x) = (1 - x) / m(x)` with `m(x)` the mean residual damage (`model2.mrl_weight`).
  The TLW parameters are illustrative.
* **Policy.** First-order Sugeno ANFIS, 12 rules, 5 inputs (SOC, voltage, frequency, ambient
  temperature, SOH), 324 parameters. Started by k-means premises and bounded least squares
  imitating a tuned droop (`warmstart.py`), then refined by PSO in closed loop (`optim2.py`).
  The Marine Predators Algorithm (MPA) is included as a comparator.
* **Safety layer.** Projection onto the safe set, rogue detection with escalation to a droop
  fallback and a recloser trip request (`fastsim2.sanity_filter`).
* **Baselines.** Standard Volt-VAR/Volt-Watt droop, droop tuned with the same PSO and cost
  (`droop_tune.py`), MPC oracle and receding-horizon MPC (second-order cone programs with CVXPY
  and CLARABEL, `mpc.py`).

## Requirements

Python 3.11 or later with

```
numpy>=2.0  scipy>=1.13  numba>=0.60  matplotlib>=3.8  cvxpy>=1.5  clarabel  pandapower>=2.14  pytest
```

`pandapower` is only needed to rebuild `net33_data.npz` and for one test. Install with
`pip install -r requirements.txt`.

## Quick check

```
python -m pytest -q tests          # 11 tests: power flow vs pandapower, simulator, droop, MPC
```

## Reproducing the paper

All runs are resumable: they checkpoint every ten iterations and can be restarted at any time.
Timings are for two CPU cores.

1. `python experiments2.py` — runs every job listed in `queue.json` (skips jobs whose output
   already exists): tuned droops (5 seeds), MPC baselines, ANFIS with MPA and PSO (10 seeds each,
   6 000 evaluations), ANFIS with the least-squares start (10 seeds), the linear-cost variant
   (10 seeds), the ablations without SOH or frequency input (5 seeds each) and the three-fold
   budget runs (3 seeds per algorithm). About 15–19 min per training run; about 25 h in total.
2. `python evaluate_r2.py` — test-set comparison (Table III), Fig. 2, the convergence plot and
   `results/summary_r2.json`.
3. `python evaluate_r2b.py` — ablations and paired tests (Table IV), three-fold budget,
   escalation threshold and false alarms, fault injection with the tuned and the standard droop as
   fallback (Table V), service life with SOH feedback (TLW, linear cost and input ablations) and the sensitivity of the weight `w(x)` to
   the TLW shape, `results/summary_r2b.json`. Service-life simulations are cached in `results/life_cache.json`.
4. `python make_tables_r2.py` — writes the LaTeX tables III–V to `paper_tables/` (or to `$PAPER_DIR`).

## Data split

| Set | Days | SOH | Seed |
|---|---|---|---|
| Training | 80 (40 normal, 40 hot) | uniform in [0.80, 1.00] | 21 |
| Validation | 10 (5 + 5) | uniform in [0.80, 1.00] | 55 |
| Test | 16 (8 + 8) × 3 SOH levels = 48 scenarios | 1.00, 0.92, 0.84 | 99 |

## File map

| File | Content |
|---|---|
| `net33.py`, `net33_data.npz` | IEEE 33-bus data, backward/forward sweep, losses, linearisation |
| `model2.py` | Parameters, load and temperature profiles, data sets, cycle life, TLW law, weight `w(x)` |
| `fastsim2.py` | numba simulator: controllers, sanity filter, escalation, faults, rainflow |
| `sim3.py` | Batch evaluation and the cost `J` (voltage, degradation, losses, filter, end SOC) |
| `anfis.py` | ANFIS parameter layout and bounds |
| `optim2.py` | MPA and PSO with validation selection and checkpoints |
| `warmstart.py` | Least-squares start imitating the tuned droop |
| `droop_tune.py` | Tuned Volt-VAR/Volt-Watt droop |
| `mpc.py`, `run_mpc.py` | MPC oracle and receding-horizon MPC |
| `experiments2.py`, `queue.json` | Resumable job runner and the full job list |
| `evaluate_r2.py`, `evaluate_r2b.py`, `make_tables_r2.py` | Evaluation, figures and tables |
| `calib_load.py` | Calibration of the load scale |
| `results/` | Trained policies (`*_s<seed>.npz`), MPC schedules, summaries, run log |
| `figures/` | Fig. 2 of the paper and the convergence plot of the training runs |

Each policy file `results/<tag>_<alg>_s<seed>.npz` stores the selected parameters `sel`
(lowest validation cost), the best training parameters `best`, their costs and the
convergence histories. Tags: `main` (cold start), `warm` (least-squares start), `lin` (linear
cost), `nosoh` and `nof` (ablations), `long` (three-fold budget).

## License

Code under the MIT License (see `LICENSE`). Result files under CC BY 4.0.

## Citation

If you use this code, please cite the paper (reference to be added after publication) and this
repository (see `CITATION.cff`).
