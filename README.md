# Degradation-aware neuro-fuzzy voltage support by battery storage — code and results

Code, trained policies and result files for the paper *When Does a Neuro-Fuzzy Policy Pay Off? Droop
and ANFIS Voltage Support by Batteries on Weak Radial Feeders, with Lifetime-Based Degradation Pricing
and a Layered Fail-Safe* (submitted to IEEE ISIE 2027; earlier titles: *Neuro-Fuzzy and Droop Voltage
Support by Battery Storage on Weak Radial Feeders with Lifetime-Based Degradation Pricing and a Layered
Fail-Safe* and *Degradation-Aware Neuro-Fuzzy Voltage Support by Battery Storage on Weak Radial Feeders
with a Bounded-Lifetime Cost and a Layered Fail-Safe*). Everything in the paper's tables and figures can be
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
  The Marine Predators Algorithm (MPA) is included as a comparator. The ANFIS outputs pass through
  the first-order low-pass filter of the tuned droop (coefficient 0.34). Since version 1.2.0 the
  main policies and ablations are trained with this filter in the loop (`alpha_out` in the job,
  tags ending in `f`); in version 1.1.0 it was added after training (`evaluate_r3.ALPHA_OUT`).
* **Safety layer.** Projection onto the safe set, rogue detection with escalation to a droop
  fallback and a recloser trip request (`fastsim2.sanity_filter`). A step is flagged when the
  request leaves the capability circle by more than `eps`, when the request (under the fallback, the
  droop's own) would push the voltage further out of the band, when below `vdir` it absorbs more
  than 0.1 S_max while the fallback droop would inject (directional check, `pdir`, version 1.2.0),
  or when the voltage sensor disagrees with a redundant measurement.
* **Baselines.** Standard Volt-VAR/Volt-Watt droop, droop tuned with the same PSO and cost
  (`droop_tune.py`), a SOC-restoring droop with three more parameters (`droop_tune.run(...,
  variant="soc")`), MPC oracle and receding-horizon MPC (second-order cone programs with CVXPY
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
python -m pytest -q tests          # 24 tests: power flow vs pandapower, simulator, droop, MPC,
                                   # filter in the loop, directional check, stability onset,
                                   # per-bus load factors, TLW shapes, pinned droop
```

## Reproducing the paper

All runs are resumable: they checkpoint every ten iterations and can be restarted at any time.
Timings are for two CPU cores.

1. `python experiments2.py` — runs every job listed in `queue.json` (skips jobs whose output
   already exists): tuned droops (5 seeds), MPC baselines, ANFIS with MPA and PSO (10 seeds each,
   6 000 evaluations), ANFIS with the least-squares start (10 seeds), the linear-cost variant
   (10 seeds), the linear cost scaled by the mean TLW weight of the training days, `w = 1.84`
   (10 seeds, tag `linc`), the ablations without SOH or frequency input (5 seeds each), the
   three-fold budget runs (3 seeds per algorithm) and the SOC-restoring droop (5 seeds,
   `droopsoc_s*.npz`). About 15–19 min per ANFIS run and 9 min per droop; about 29 h in total.
2. `python evaluate_r3.py` — test-set comparison (Table II of the paper), Fig. 2, the cost
   without the end-of-day SOC term, the reactive-power oscillation with and without the output
   filter, `results/summary_r3.json`.
3. `python evaluate_r3b.py` — ablations and paired tests (TLW against the unscaled and the scaled
   linear cost), three-fold budget, escalation threshold and false alarms, fault injection in one
   window and over the grid of 10 policies × 48 test scenarios × 6 onsets (Table III), service life
   with SOH feedback and the sensitivity of the weight `w(x)` to the TLW shape,
   `results/summary_r3b.json`. Service-life simulations are cached in `results/life_cache.json`.
4. `python make_tables_r3.py` — writes Tables II and III of the paper to `paper_tables/` (or to
   `$PAPER_DIR`).

Paper revision R4 (version 1.2.0) adds:

5. Copy `queue_r4_filter.json` to `queue.json` and run `python experiments2.py` (or, on Windows,
   `run_r4_queue_windows.bat`): 40 jobs with the output filter in the training loop (tags `warmf`,
   `linf`, `lincf`, `nosohf`, `noff`), about 9.5 min each on an Intel i7-9750H (Python 3.15.2).
6. `python evaluate_r4.py` — test metrics, reactive-power oscillation and service life of the R3
   and R4 families, `results/summary_r4.json`.
7. `python evaluate_r4b.py` — escalation threshold, directional threshold `vdir` (chosen on the
   training and validation days only), false alarms, fault injection (one window and the grid),
   visited-state loop gain, `results/summary_r4b.json`.
8. `python stability_r4.py` — onset gain of the 1-min loop on the exact AC feeder,
   `results/stability_onset.json`.
9. `python make_tables_r4.py --tex DIR` — every number of the paper (`results/paper_numbers_r4.json`)
   and Tables II–IV; `python make_fig2_r4.py` — Fig. 2; `python verify_r4_numbers.py DIR` checks
   each number quoted in the LaTeX source in `DIR` against the result files.
   `analyze_r4.py` gives a broader statistical summary (`results/summary_r4_stats.json`).

Paper revision R5 (version 1.3.0) adds:

10. `python robustness_r5.py` — heterogeneous, branch-level loads on the 48 test scenarios, without
    retraining (two levels, see below), false alarms and sign-inversion detection on those days,
    `results/robustness_r5.json`.
11. `python make_tables_r5.py --tex DIR` — every number of the R5 paper
    (`results/paper_numbers_r5.json`) and its tables; `python verify_r5_numbers.py` checks each
    number quoted in the LaTeX source in `paper_r5/` (61 checks).
12. `python timing_r5.py` — time of one fitness evaluation (one candidate over the 80 training
    days) with and without the output filter in the loop, `results/timing_r5.json`: about 0.19 s on
    two cloud cores in both cases (the filter adds one multiply-add per step and set-point).

Paper revision R6 (version 1.4.0) adds:

13. Twenty more training jobs (`queue_r6.json`; Windows: `run_r6_queue_windows.bat`, or the two halves
    `run_r6_tlw_windows.bat` and `run_r6_droops_windows.bat`): the TLW law with the shapes (1, 8, 5) and
    (1, 2, 1), seeds 1-5 on the same initial swarms as `warmf` (cost modes `tlw:1,8,5`, `tlw:1,2,1`), and seeds
    6-10 of both droops. The deployed tuned droop (LSE start, fallback) stays the best of seeds 1-5.
14. `python evaluate_r3.py`, `python evaluate_r3b.py`, `python analyze_r4.py` — the droop baselines, lives and
    statistics with ten droop seeds; `python evaluate_r6.py` — service life against the price level
    (`results/summary_r6_tlw.json`); `python robustness_r6.py` — heterogeneous loads with ten droop seeds.
15. `python make_tables_r6.py --tex DIR`, `python make_fig2_r6.py`, `python verify_r6_numbers.py` (62 checks
    against the LaTeX source in `paper_r6/`).

Paper revision R7 (version 1.5.0) adds:

16. Forty training jobs on the search budget (`queue_r7.json`; Windows: `run_r7_windows.bat`): the ANFIS with
    40 000 evaluations from the same swarms as `warmf` (`warmf40k`, seeds 1-10; its first 6 000 evaluations are
    bit-identical to `warmf`), with 90 particles (`warmf40kp90`, 1-5), from a random swarm (`coldf40k`, 1-5), with
    velocity limits of 10 and 40 % at 6 000 evaluations (`warmfv10`, `warmfv40`, 1-5), and the SOC-restoring droop
    with 40 000 evaluations (`droopsoc40k`, 1-10). About 440 s per 40 000-evaluation job on an Intel Core Ultra machine.
17. Ten training jobs with a penalty on the loop gain (`queue_r8.json`; Windows: `run_r8_windows.bat`): 40 000
    evaluations from the `warmf` swarms (`warmf40kg`, seeds 1-10), adding to `J` ten times the mean of
    `max(Gamma - 4, 0)^2` over the states visited every 5 min of the training days (job fields `gain_cap` 4.0 and
    `w_gain` 10). About 4 300-5 400 s per job on a six-core laptop.
18. `python evaluate_r7.py` (`results/summary_r7_budget.json`), `python stability_r7.py`
    (`results/stability_r7.json`, visited loop gain and filtered chatter), `python evaluate_r8.py`
    (`results/summary_r8.json`), then `python make_tables_r7.py --tex DIR` (`results/paper_numbers_r7.json` and
    Table II) and `python verify_r7_numbers.py` (75 checks against the LaTeX source in `paper_r7/`).

Paper revision R8 (version 1.5.1) adds:

19. `python location_sensitivity.py` — voltage sensitivities S_P and S_Q at every load bus (exact AC solution,
    load multipliers 0.4, 1.0 and 1.4), the largest visited loop gain of each trained ANFIS policy if it were
    connected at each bus, and, at bus 18, the gain with the sensitivity taken at each test state's load
    (`results/location_sensitivity.json`). `python verify_r8_numbers.py` checks the R8 text in `paper_r8/` (80 checks).

Paper revision R9 (version 1.5.2) adds:

20. `python measured_loads.py` — every trained policy (SOC-restoring droop, ANFIS with 6 000, 40 000 and 40 000
    evaluations with the gain penalty; 10 seeds each) on two measured typical hot-day load shapes, without
    retraining: `data/load_shape_residential.csv` and `data/load_shape_commercial.csv` (averages of hot days at
    15 min from two 13.2 kV feeders of a Panamanian distributor; anonymized, stored only as active power in per unit
    of the daily peak and the ratio Q/P). Each shape replaces the load of the 24 hot test days at three scalings
    (same daily energy, same cost without BESS, same peak as the synthetic hot days), plus moderate branch-level
    deviations and the measured power factor at the main scaling, and with the ambient temperature shifted to the
    residential load peak (`--tamb` runs only that part). Results in `results/measured_loads.json` and
    `results/measured_loads_tamb_shift.json`; `python verify_r9_numbers.py` checks the R9 text in `paper_r9/`
    (76 checks).

Paper revision R10 (version 1.6.0) adds:

21. Twenty training jobs without the ambient-temperature input (`queue_r10.json`; Windows: `run_r10_windows.bat`;
    mask 11101): 6 000 evaluations (`warmfnoT`, seeds 1-10) and 40 000 (`warmfnoT40k`, seeds 1-10), from the same
    droop imitation (fitted for that input set) and swarms. About 1 min (6 000) and 63 min (40 000) per job on an
    Intel Core Ultra desktop. `python evaluate_r10.py` evaluates them on the synthetic test set and on the measured
    shapes of step 20 (`results/summary_r10_notamb.json`); `python verify_r10_numbers.py` checks the R10 text in
    `paper_r10/` (77 checks).

Version 1.0.0 (paper revision R2) used `evaluate_r2.py`, `evaluate_r2b.py` and `make_tables_r2.py`,
without the output filter and with the plausibility rule judged on the applied set-point; they
are kept in that release on Zenodo.

## Seeds

Every training job carries its seed in `queue.json` (R3 runs) and `queue_r4_filter.json` (R4 runs,
the policies of the paper): field `seed`, 1–10 for the ANFIS families, 1–5 for the droops and the
ablations. The seed fixes the initial swarm, so jobs with the same seed and tag family start from
the same particles. The data sets use fixed seeds (table below); the heterogeneous loads use 2027
(moderate) and 2028 (strong).

## Data split

| Set | Days | SOH | Seed |
|---|---|---|---|
| Training | 80 (40 normal, 40 hot) | uniform in [0.80, 1.00] | 21 |
| Validation | 10 (5 + 5) | uniform in [0.80, 1.00] | 55 |
| Test | 16 (8 + 8) × 3 SOH levels = 48 scenarios | 1.00, 0.92, 0.84 | 99 |

## Settings the paper lists as archived

Search bounds of the tuned droop (`droop_tune.py`, order of `fastsim2.DP_NAMES`):
`V_q ∈ [0.93, 1.02]`, `Δ_q ∈ [0.01, 0.10]`, `q_m ∈ [0, 1]`, `V_d ∈ [0.92, 1.00]`,
`Δ_d ∈ [0.01, 0.10]`, `p_d ∈ [0, 1]`, `V_c ∈ [0.95, 1.03]`, `Δ_c ∈ [0.005, 0.06]`,
`p_c ∈ [0, 1]`, `α_D ∈ [0.05, 1]` (pu and per-unit fractions). SOC-restoring droop, three more:
gain `k_s ∈ [0, 1]`, start hour `h_r ∈ [12, 23.5]` h, voltage gate `V_r ∈ [0.93, 1.02]` pu.

ANFIS bounds (`anfis.py`): centres `c ∈ [−0.2, 1.2]`, widths `a ∈ [0.05, 1]`, slopes
`b ∈ [1, 4]` (normalized inputs), consequents `p ∈ [−2, 2]`.

MPC oracle (`mpc.oracle`): at most four solves (three extra iterations shared by the fixed point
of the calibrated depth and the re-linearisation); the depth is updated when it changes by more
than 5 %, the program is re-linearised when the PCC voltage error on violated knots exceeds
1e-3 pu, and the iterate with the lowest replayed `J` is kept. Clarabel, gap and feasibility
tolerances 1e-6.

Constants (`model2.P`): cell efficiencies 0.98; converter losses `0.01 S + 0.01 S²/S_max`;
loss price 120 USD/MWh; SOC window [0.10, 0.90]; ramp limits 5 % (P) and 10 % (Q) of `S_max` per
minute; container `T_set = 25 °C`, residual coupling 0.3, rise 4 °C at rated power, 45 °C limit;
C-rate factor `exp(−0.3 (C − 0.25))`; Arrhenius `E_a/k_B = 5800 K`, `T_ref = 298.15 K`; cycle life
3 221 cycles at 80 % depth, exponent 1.72; end of life at SOH 0.80; TLW `λ = 1`, `κ = 5`,
`ζ = 3`. The aging constants are illustrative.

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
| `evaluate_r3.py`, `evaluate_r3b.py`, `make_tables_r3.py` | Evaluation, figures and tables (R3) |
| `evaluate_r4.py`, `evaluate_r4b.py`, `analyze_r4.py`, `stability_r4.py` | R4 evaluation, safety layer, statistics, stability |
| `make_tables_r4.py`, `make_fig2_r4.py`, `verify_r4_numbers.py` | R4 numbers, tables, Fig. 2 and their check |
| `queue_r4_filter.json`, `run_r4_queue_windows.bat` | R4 job list and Windows runner |
| `hetero_r5.py`, `robustness_r5.py`, `timing_r5.py` | R5 per-bus load factors, heterogeneous-load test, timing |
| `make_tables_r5.py`, `verify_r5_numbers.py`, `paper_r5/` | R5 numbers, tables, their check and the LaTeX source it reads |
| `calib_load.py` | Calibration of the load scale |
| `results/` | Trained policies (`*_s<seed>.npz`), MPC schedules, summaries, run log |
| `figures/` | Fig. 2 of the paper (`fig2_day_r4.*`; R3: `fig2_day_r3.*`) |

Each policy file `results/<tag>_<alg>_s<seed>.npz` stores the selected parameters `sel`
(lowest validation cost), the best training parameters `best`, their costs and the
convergence histories. Tags: `main` (cold start), `warm` (least-squares start), `lin` (linear
cost), `linc` (linear cost with `w = 1.84`), `nosoh` and `nof` (ablations), `long` (three-fold
budget), and the same families trained with the output filter in the loop (`warmf`, `linf`, `lincf`,
`nosohf`, `noff`); `droop_s*` and `droopsoc_s*` hold the tuned and the SOC-restoring droops.

## Changes in version 1.1.0 (paper revision R3)

* ANFIS evaluated with a first-order output filter (coefficient 0.34, as in the tuned droop),
  added after training: it removes a minute-to-minute oscillation of the reactive power and
  leaves the test cost unchanged.
* Plausibility rule of the escalation judged on the requested set-point (under the fallback, the
  droop's own) with no margin beyond the band; this removes spurious trips after a sign inversion.
* New arms: linear cost scaled by the mean TLW weight of the training days (`linc`) and a
  SOC-restoring droop (`droopsoc`).
* Fault injection extended to all ten policies, all 48 test scenarios and six onset times.
* With version-1.0.0 settings (`alpha_out = 1`, `plaus_req = 0`, `plaus_margin = 0.01`) the
  simulator reproduces the earlier results exactly.

## Changes in version 1.2.0 (paper revision R4)

* Output filter inside the training and validation loop (`sim3.fitness_fn(..., alpha_out)`,
  job field `alpha_out`); the 40 R4 policies are in `results/` (`warmf_PSO_s*`, `*f_rule_s*`).
* Directional check of the escalation (`fastsim2`, `pdir`, `vdir`; off by default, so earlier
  results are reproduced exactly); its threshold is chosen on training and validation days.
* Small-signal stability analysis of the 1-min loop (`stability_r4.py`, visited-state gain in
  `evaluate_r4b.py`).
* Escalation threshold re-set for the filtered policies (`eps = 1.01`).
* With the default settings the simulator reproduces version 1.1.0 (`tests/test_r4_changes12.py`).

## Changes in version 1.3.0 (paper revision R5)

* Optional per-bus load factor in the simulator: `fastsim2.run(..., mult, hb, ...)` multiplies the
  load of bus `i` by `mult[s, t] * hb[s, t, i]`; `sim3` passes `scenario["hb"]` when present and a
  (1, 1, 1) array of ones otherwise, so every earlier result is reproduced exactly
  (`tests/test_hetero_r5.py`; R4 test cost of seed 1 unchanged).
* Heterogeneous-load test (`hetero_r5.py`, `robustness_r5.py`): six zones (three trunk sections,
  three laterals); per zone and scenario the factor is 1 plus an AR(1) deviation (coefficient 0.98
  per minute, stationary standard deviation 5 % or 10 %) plus Poisson spikes (2 or 3 a day,
  15–20 % or 30–40 %, 15–60 min). The policies are not retrained.
* R5 tables and checks (`make_tables_r5.py`, `verify_r5_numbers.py`); seeds, search bounds,
  MPC criteria and constants listed above, since the six-page paper refers to the archive for them.

## Changes in version 1.4.0 (paper revision R6)

* `model2.cost_weight`: cost mode `tlw:lambda,kappa,zeta` for the TLW law of another shape.
* `summary_r3.json` and `summary_r3b.json` now hold ten seeds of each droop, so `verify_r5_numbers.py` passes
  59 of its 61 checks here (the oracle share of the SOC-restoring droop and its gap to the oracle, now from ten
  seeds); v1.3.0 reproduces the R5 paper in full.
* `warmstart.tuned_droop` and `evaluate_r3.py` pick the deployed tuned droop among seeds 1-5 only
  (`R3_DROOP_SEEDS`), so the ten-seed droops leave every earlier policy unchanged.
* Runs: TLW shapes (1, 8, 5) and (1, 2, 1) (`tlw185f`, `tlw121f`, seeds 1-5) and droop seeds 6-10, trained on
  an Intel Core Ultra machine (about 67 s per job); the warm-start parameters and droops 1-5 used there are
  byte-identical to those of the earlier runs.
* Results: across the 25 policies at five mean price levels (1.00, 1.48, 1.84, 1.84, 2.95), the service life
  rises with the level (Spearman rho 0.84, p < 0.001) while the test cost does not (rho -0.17, p = 0.41).

## Changes in version 1.6.0 (paper revision R10)

* Input ablation (`queue_r10.json`, `run_r10_windows.bat`, `evaluate_r10.py`, `verify_r10_numbers.py`); no change to
  the simulator or to any earlier result.
* Results: without the temperature input, the 40 000-evaluation ANFIS matched the SOC-restoring droop on the synthetic
  test days (33.7, p = 0.91; 32.8 with the input) and on the residential shape (84.5 against 85.5, p = 0.19), fell
  behind it on the commercial shape (67.9 against 63.6, p < 0.001) and exceeded the stability limit in all ten seeds
  on the synthetic days. The advantage of the scaled-budget ANFIS rested on the temperature as a load proxy.
* `make_fig_day_r9.py`: Fig. 1 at 3.45 x 2.1 in (same data).

## Changes in version 1.5.3 (paper revision R9, layout)

* `make_fig_day_r9.py`: the day figure of the paper, taller (3.45 x 2.45 in) and with one-line axis labels; same
  data as `make_fig2_r6.py` (checked: `results/fig_day_r9.json` equals `fig_day_r6.json`).
* Paper source (`paper_r9/`): Times-compatible math fonts (`txfonts`), so that italic and Greek letters match the
  text; the thermal derating factor is written Theta_T. No number changed (`verify_r9_numbers.py`, 76 checks).

## Changes in version 1.5.2 (paper revision R9)

* `fastsim2.run` and `sim3`: optional factor `qr[s, t]` on the reactive loads (scenario key `qr`), to give them a
  measured power factor. Without it, every result is bit-identical to 1.5.1 (checked on the test costs and by
  `tests/test_r9.py`).
* New: `measured_loads.py`, `verify_r9_numbers.py`, `tests/test_r9.py`, the two load shapes in `data/`.
* Results: on the commercial shape (midday peak) the 40 000-evaluation ANFIS tied with the droop (62.0 against 63.6,
  p = 0.09); on the residential shape (evening peak) the droop beat every ANFIS family (85.5 against 87.5-97.5,
  p <= 0.04). The ANFIS had learned the ambient temperature, which peaks with the synthetic loads, as a load proxy:
  with the temperature shifted to the residential load peak, the 40 000-evaluation ANFIS beat the droop (83.0,
  p = 0.02). In none of the ten measured-load sets did an ANFIS beat the droop significantly.

## Changes in version 1.5.1 (paper revision R8)

* New scripts `location_sensitivity.py` and `verify_r8_numbers.py`. No change to the simulator or to any result
  of 1.5.0.
* Results: bus 18 has the largest voltage sensitivity of the feeder (next: bus 17 at 94 %, bus 33 at 60 %), and for
  every trained policy the largest visited gain over the 32 possible connection buses is the one at bus 18. With
  load-dependent sensitivities at bus 18, one 6 000-evaluation policy and eight unpenalized 40 000-evaluation
  policies exceed the limit 4.88, as with the nominal ones, and no gain-penalized policy does (largest gain 4.6).

## Changes in version 1.5.0 (paper revision R7)

* `optim2.pso`: velocity limit as a parameter (`vfrac`, default 0.2 of the range); `experiments2.py`: job fields
  `pop`, `vfrac`, `tag` (droops), `gain_cap` and `w_gain`.
* `fastsim2.py`: optional training penalty on the loop gain of the ANFIS (parameters `I_GCAP`, `I_GSP`, `I_GSQ`,
  `I_WG`, result `R_GPEN`); the gain is the central difference of the raw output with respect to the measured
  voltage, projected on the PCC sensitivities of `net33.linearize(1.0)`, every 5 min. Off by default
  (`gain_cap` 0), so every earlier run and result is unchanged (checked: the training cost of the `warmf` seed-1 policy is
  reproduced to the last digit). `sim3.fitness_fn(..., gain_cap, w_gain)` passes it to the simulator; test costs never
  include it.
* Results: the SOC-restoring droop converged before 6 000 evaluations (33.7 with 40 000); the ANFIS with
  40 000 evaluations reached 32.8 (99.1 % of the oracle's cost reduction) but its visited loop gain exceeded the
  small-signal limit 4.88 in eight of ten seeds; with the gain penalty it reached 33.0 (99.0 %), stayed below
  the limit in all ten seeds (maximum 3.1-4.7) and still beat the droop (p = 0.01).

## License

Code under the MIT License (see `LICENSE`). Result files under CC BY 4.0.

## Citation

If you use this code, please cite the archived release, D. Quintanilla, *Degradation-aware
neuro-fuzzy voltage support by battery storage: code and results*, version 1.6.0, Zenodo, 2026,
doi: [10.5281/zenodo.24764730](https://doi.org/10.5281/zenodo.24764730) (all versions; see
`CITATION.cff`), and the paper once it is published.
