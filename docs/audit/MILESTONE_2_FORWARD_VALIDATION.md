# Milestone 2: validation of the forward SBINN

Date: 2026-11-16/17. Scope: the completed `forward_ic` run (checkpoint `runs/forward_ic/final.pt`),
evaluated against an independent high-accuracy reference. No training was run except a
2,000-iteration determinism replay (FORWARD_REPRODUCIBILITY.md). Implementation (`model.py`,
`sbinn.py`) unchanged; new code is evaluation-only (`evaluation.py`, `validate_forward.py`,
`forward_figures.py`, `forward_replay_check.py`, `tests/test_forward_validation.py`).

Reproduce everything: `PYTHONPATH=src .venv/bin/python scripts/validate_forward.py` (about 15 to
40 s, about 0.6 GB RAM). Outputs: `results/validation/forward/`.

## 1. Scope and status of the forward experiment

The paper (and the reference code `lu-group/sbinn@2d2639a`) contain **no standalone forward
experiment** for the ultradian model. `forward_ic` is an extension of the published
methodology: same network, features and residual, but no data, no terminal state and no
inferred parameters.

## 2. Information audit (what the forward network was given)

Verified statically from `results/forward_ic/config.json`, `history.json`, the checkpoint, and
`scripts/run_experiment.py` (forward branch), and dynamically by
`test_forward_training_uses_no_data_and_no_terminal_state`.

| Item | Finding | Evidence |
|---|---|---|
| Physical parameters | all 21 fixed at nominal values; 0 inferred | `infer: []`; checkpoint `params.raw` has 0 elements |
| Data loss | none: every logged data loss is NaN | `history.json`; `have_data = False` because no `t_obs` is passed |
| Supervised stage 1 | not run | no stage-1 entries in `history.json` |
| Initial state | x(0) = [36, 44, 11000, 0, 0, 0] imposed exactly by the output transform | `x0` buffer; x̂(0) − x(0) = 0 for all states |
| Terminal state x(1799) | **not used**: no `x1` buffer; `ic` mode has no terminal term | checkpoint keys `x0`, `scale` only |
| Interior reference trajectories | **not used** as targets; the reference is computed only after training, for the summary | code path; test with `simulate` patched out |
| Forcing | meal times, amounts and k known (training meals only; 2000-min meal never used) | `MEAL_T_TRAIN` |
| Unused file | `results/forward_ic/glucose_observations.csv` was written by the runner but is **not read** in the forward branch | `run_experiment.py`: `data_kw = {}` |
| Misleading config fields | `params: test1`, `init: center`, `stage1: 10000`, `n_obs: 360`, `w_data` appear in `config.json` but are ignored for the forward problem | `run_experiment.py` forward branch |

**Reference-derived information that was used (disclosed):**

1. **Output scale** s = [100, 100, 3000, 100, 100, 100]. These magnitudes were chosen by the
   author after seeing the simulated solution (G − G(0) spans about −2,700 to +11,400 mg; insulin
   states reach about 600 mU). This is order-of-magnitude information, analogous to the paper's
   rule of scaling outputs by the mean magnitude of the solution, which also needs a solution
   estimate.
2. **Feature frequencies** sin(k · 0.01 t), k = 1..5, taken from the paper/reference code, where
   they were chosen from the observed periodicity of the dynamics.
3. **Time constant of the initial-condition factor** τ = 10 min: chosen a priori, not tuned.
4. **Learning-rate schedule** (halve every 50,000 iterations): fixed at launch, not tuned on the
   reference.

No hyper-parameter was tuned against the reference solution (one forward run only).

## 3. Metric definitions

For a state x_s, prediction x̂_s and evaluation set {t_i}, i = 1..N:

| Metric | Definition |
|---|---|
| Relative L2 | ‖x̂ − x‖₂ / ‖x‖₂ over the N points |
| RMSE | sqrt( (1/N) Σ (x̂_i − x_i)² ) |
| NRMSE | RMSE / (max x − min x), max and min of the reference over the full training domain (same denominator for every subset) |
| MAE | (1/N) Σ \|x̂_i − x_i\| |
| Max AE | max_i \|x̂_i − x_i\| |
| IC error | \|x̂(0) − x(0)\| |
| Residual (physical) | r_s(t) = dx̂_s/dt − f_s(x̂(t), t; p), dx̂/dt by forward-mode AD, float32 |
| Normalised residual | RMS(r_s) / RMS(f_s(x(t))), the denominator over the reference on the full domain: G 94.55 mg/min, Ip 2.917, Ii 2.572, h1 2.071, h2 1.580, h3 1.274 mU/min |
| Training-units residual | w_s · mean(r_s²) with w = [1, 1, 0.01, 1, 1, 1], i.e. the quantity in the training loss |

Reference: DOP853, rtol 1e-13 (FORWARD_NUMERICAL_REFERENCE.md), accurate to about 5e-12 relative.

## 4. Evaluation sets

| Set | Definition | N |
|---|---|---|
| collocation | t = 0, 1, ..., 1799 (the training collocation points; the original `rel_l2` in `summary.json` used this set) | 1,800 |
| unseen_interior | dense grid dt = 0.1 min on [0, 1799] minus all integers, plus 2,000 uniform random times (seed 0) minus integers | 18,191 |
| unseen_near_meals | unseen times with t_j − 30 ≤ t ≤ t_j + 60 for a meal t_j | 2,724 |
| unseen_away_from_meals | the remaining unseen times | 15,467 |
| full_domain | dense grid plus random times (includes collocation points) | 19,991 |
| temporal_extrapolation_1799_2000 | 1799.1 ≤ t < 2000, dt = 0.1, outside the training window | 2,010 |

Unseen interior times are **interpolation** inside the training window, not extrapolation.
The forward problem has no observation times, so "unseen" means "not a collocation point".

## 5. State-wise errors

IC error is exactly 0 for all six states (imposed by construction, not learned).

### 5.1 Collocation times (original evaluation grid)

| State | Unit | N | rel L2 | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| Ip | mU | 1800 | 1.78e-04 | 1.48e-02 | 4.38e-05 | 1.02e-02 | 1.17e-01 |
| Ii | mU | 1800 | 8.76e-05 | 1.51e-02 | 3.60e-05 | 1.16e-02 | 5.14e-02 |
| G | mg | 1800 | 2.64e-04 | 2.96e+00 | 2.83e-04 | 4.88e-01 | 7.92e+01 |
| h1 | mU | 1800 | 1.36e-04 | 1.08e-02 | 3.67e-05 | 8.46e-03 | 4.03e-02 |
| h2 | mU | 1800 | 1.27e-04 | 9.71e-03 | 3.93e-05 | 7.98e-03 | 3.27e-02 |
| h3 | mU | 1800 | 1.47e-04 | 1.10e-02 | 5.04e-05 | 8.13e-03 | 4.77e-02 |


### 5.2 Unseen interior times

| State | Unit | N | rel L2 | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| Ip | mU | 18191 | 1.79e-04 | 1.48e-02 | 4.40e-05 | 1.03e-02 | 1.16e-01 |
| Ii | mU | 18191 | 8.74e-05 | 1.51e-02 | 3.59e-05 | 1.15e-02 | 5.15e-02 |
| G | mg | 18191 | 1.26e-04 | 1.42e+00 | 1.35e-04 | 4.15e-01 | 5.66e+01 |
| h1 | mU | 18191 | 1.36e-04 | 1.07e-02 | 3.66e-05 | 8.44e-03 | 4.11e-02 |
| h2 | mU | 18191 | 1.27e-04 | 9.69e-03 | 3.92e-05 | 7.96e-03 | 3.27e-02 |
| h3 | mU | 18191 | 1.48e-04 | 1.10e-02 | 5.04e-05 | 8.14e-03 | 4.79e-02 |


### 5.3 Unseen times near meals ([t_j - 30, t_j + 60])

| State | Unit | N | rel L2 | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| Ip | mU | 2724 | 1.96e-04 | 3.19e-02 | 9.46e-05 | 2.39e-02 | 1.16e-01 |
| Ii | mU | 2724 | 9.09e-05 | 2.33e-02 | 5.54e-05 | 2.06e-02 | 5.15e-02 |
| G | mg | 2724 | 2.62e-04 | 3.54e+00 | 3.38e-04 | 1.14e+00 | 5.66e+01 |
| h1 | mU | 2724 | 1.17e-04 | 1.69e-02 | 5.76e-05 | 1.48e-02 | 4.11e-02 |
| h2 | mU | 2724 | 1.23e-04 | 1.52e-02 | 6.13e-05 | 1.27e-02 | 3.27e-02 |
| h3 | mU | 2724 | 1.95e-04 | 1.95e-02 | 8.93e-05 | 1.61e-02 | 4.79e-02 |


### 5.4 Unseen times away from meals

| State | Unit | N | rel L2 | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| Ip | mU | 15467 | 1.53e-04 | 8.94e-03 | 2.65e-05 | 7.88e-03 | 2.81e-02 |
| Ii | mU | 15467 | 8.56e-05 | 1.31e-02 | 3.12e-05 | 9.92e-03 | 3.85e-02 |
| G | mg | 15467 | 3.64e-05 | 3.92e-01 | 3.75e-05 | 2.87e-01 | 1.82e+00 |
| h1 | mU | 15467 | 1.53e-04 | 9.23e-03 | 3.15e-05 | 7.32e-03 | 3.09e-02 |
| h2 | mU | 15467 | 1.29e-04 | 8.37e-03 | 3.39e-05 | 7.11e-03 | 2.43e-02 |
| h3 | mU | 15467 | 1.26e-04 | 8.71e-03 | 3.98e-05 | 6.75e-03 | 3.14e-02 |


### 5.5 Full training domain

| State | Unit | N | rel L2 | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| Ip | mU | 19991 | 1.79e-04 | 1.48e-02 | 4.40e-05 | 1.03e-02 | 1.17e-01 |
| Ii | mU | 19991 | 8.74e-05 | 1.51e-02 | 3.59e-05 | 1.15e-02 | 5.15e-02 |
| G | mg | 19991 | 1.44e-04 | 1.62e+00 | 1.55e-04 | 4.22e-01 | 7.92e+01 |
| h1 | mU | 19991 | 1.36e-04 | 1.07e-02 | 3.66e-05 | 8.44e-03 | 4.11e-02 |
| h2 | mU | 19991 | 1.27e-04 | 9.69e-03 | 3.92e-05 | 7.96e-03 | 3.27e-02 |
| h3 | mU | 19991 | 1.48e-04 | 1.10e-02 | 5.04e-05 | 8.14e-03 | 4.79e-02 |


### 5.6 Temporal extrapolation, 1799 < t < 2000 (reported separately)

Forcing available to the model: the three training meals (no meal occurs in this window). The
network was never trained beyond t = 1799.

| State | Unit | N | rel L2 | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| Ip | mU | 2010 | 5.49e-01 | 2.72e+01 | 8.05e-02 | 2.12e+01 | 4.59e+01 |
| Ii | mU | 2010 | 2.10e-01 | 2.47e+01 | 5.87e-02 | 2.12e+01 | 3.40e+01 |
| G | mg | 2010 | 1.67e-01 | 1.78e+03 | 1.69e-01 | 1.31e+03 | 3.22e+03 |
| h1 | mU | 2010 | 3.99e-01 | 1.97e+01 | 6.73e-02 | 1.55e+01 | 4.13e+01 |
| h2 | mU | 2010 | 2.71e-01 | 1.34e+01 | 5.44e-02 | 1.03e+01 | 2.66e+01 |
| h3 | mU | 2010 | 2.06e-01 | 1.02e+01 | 4.67e-02 | 8.58e+00 | 1.75e+01 |


### 5.7 Interpretation

1. **Interpolation is as accurate as the collocation fit.** For Ip, Ii, h1, h2, h3, relative L2
   on unseen interior times equals the collocation value to within 1% (e.g. Ip 1.79e-4 vs
   1.78e-4). There is no sign of overfitting to collocation points.
2. **G is dominated by the meal kinks.** G's relative L2 is 2.6e-4 on collocation times but 3.6e-5
   on unseen times away from meals. The largest G error, 79.2 mg (0.75% of G), is at
   t = 300.0 exactly, a meal time and a collocation point. Errors at the other meals are
   58.3 mg (t = 650) and 74.8 mg (t = 1100). G's true derivative jumps by m_j k there, while the
   network is smooth (swish), so it rounds the corner over about ±1 min.
3. **Error budget at the kinks (verified).** Since d e/dt = r + [f(x̂) − f(x)], the change of the
   G error over [t_j − 3, t_j] should equal ∫ r_G dt when the residual dominates:

   | Meal | ∫ r_G dt over [t_j − 3, t_j] | e_G(t_j) − e_G(t_j − 3) | e_G(t_j) |
   |---|---|---|---|
   | 300 | 78.9 mg | 78.7 mg | 79.2 mg |
   | 650 | 59.7 mg | 59.2 mg | 58.3 mg |
   | 1100 | 75.4 mg | 75.1 mg | 74.8 mg |

   (`meal_kink_error_budget.csv`.) The local G error at each meal is explained by the residual
   in the smoothing interval. After the meal, the error falls back to a few mg within about 2 min (fig6).
4. **Largest errors of the other states** (full domain): Ip 0.117 mU at t = 651.0 (1 min after
   a meal), Ii 0.051 mU at t = 308.1, h1 0.041 mU at t = 309.5, h3 0.048 mU at t = 325.2, h2
   0.033 mU at t = 1149.8. All lie inside the meal windows [t_j − 30, t_j + 60]; each is at most 0.035% of
   that state's range over the training window (Ip: 0.117 / 337 mU).
5. **No temporal extrapolation.** Beyond the training window the error grows to 17% to 55%
   relative L2 within 200 min. The network is a surrogate of the trajectory on [0, 1799] only;
   forecasting requires re-solving the ODE (as done for the inverse problem) or training on a
   longer window.

## 6. Governing-equation residuals

Physical units, evaluated by forward-mode AD at unseen times and, for comparison, at the
collocation points. The meal-jump window |t − t_j| ≤ 1 min is reported separately; this
half-width was chosen from the residual profile (|r_G| ≈ 200 mg/min at ±0.1 min, ≈ 55 at
±0.5 min, below 0.5 beyond ±1 min).

### 6.1 Unseen times, |t − t_j| > 1 min
| Equation | Unit | N | RMS | mean abs | max abs | RMS / RMS(f) | w_s mean r^2 |
|---|---|---|---|---|---|---|---|
| Ip | mU/min | 18132 | 5.30e-03 | 2.99e-03 | 8.49e-02 | 1.82e-03 | 2.81e-05 |
| Ii | mU/min | 18132 | 1.81e-03 | 1.35e-03 | 1.08e-02 | 7.04e-04 | 3.28e-06 |
| G | mg/min | 18132 | 2.01e-01 | 4.15e-02 | 6.63e+00 | 2.13e-03 | 4.05e-04 |
| h1 | mU/min | 18132 | 1.92e-03 | 1.42e-03 | 1.59e-02 | 9.27e-04 | 3.68e-06 |
| h2 | mU/min | 18132 | 1.50e-03 | 1.19e-03 | 9.39e-03 | 9.47e-04 | 2.24e-06 |
| h3 | mU/min | 18132 | 2.22e-03 | 1.55e-03 | 3.28e-02 | 1.74e-03 | 4.92e-06 |

### 6.2 Unseen times, |t - t_j| <= 1 min
| Equation | Unit | N | RMS | mean abs | max abs | RMS / RMS(f) | w_s mean r^2 |
|---|---|---|---|---|---|---|---|
| Ip | mU/min | 59 | 9.12e-02 | 7.84e-02 | 1.83e-01 | 3.13e-02 | 8.33e-03 |
| Ii | mU/min | 59 | 6.95e-03 | 5.66e-03 | 1.74e-02 | 2.70e-03 | 4.83e-05 |
| G | mg/min | 59 | 8.89e+01 | 6.90e+01 | 2.03e+02 | 9.41e-01 | 7.91e+01 |
| h1 | mU/min | 59 | 6.08e-03 | 4.22e-03 | 1.69e-02 | 2.94e-03 | 3.70e-05 |
| h2 | mU/min | 59 | 4.62e-03 | 3.32e-03 | 1.04e-02 | 2.93e-03 | 2.14e-05 |
| h3 | mU/min | 59 | 2.95e-02 | 2.53e-02 | 6.17e-02 | 2.31e-02 | 8.68e-04 |

### 6.3 Collocation points (training locations)
| Equation | Unit | N | RMS | mean abs | max abs | RMS / RMS(f) | w_s mean r^2 |
|---|---|---|---|---|---|---|---|
| Ip | mU/min | 1800 | 5.32e-03 | 3.04e-03 | 7.74e-02 | 1.82e-03 | 2.83e-05 |
| Ii | mU/min | 1800 | 1.83e-03 | 1.36e-03 | 8.78e-03 | 7.13e-04 | 3.36e-06 |
| G | mg/min | 1800 | 6.56e-02 | 3.33e-02 | 8.18e-01 | 6.94e-04 | 4.31e-05 |
| h1 | mU/min | 1800 | 1.97e-03 | 1.43e-03 | 1.72e-02 | 9.53e-04 | 3.89e-06 |
| h2 | mU/min | 1800 | 1.51e-03 | 1.19e-03 | 8.11e-03 | 9.53e-04 | 2.27e-06 |
| h3 | mU/min | 1800 | 2.25e-03 | 1.57e-03 | 2.84e-02 | 1.76e-03 | 5.04e-06 |

### 6.4 Sensitivity to the excluded meal window (G and Ip; all states in `residual_meal_window_sensitivity.csv`)

| Excluded half-width [min] | RMS r_G [mg/min] | max \|r_G\| | RMS r_Ip [mU/min] | max \|r_Ip\| |
|---|---|---|---|---|
| 0 | 5.07 | 203.5 | 7.42e-3 | 0.183 |
| 0.5 | 0.971 | 51.8 | 6.23e-3 | 0.171 |
| 1 | 0.201 | 6.63 | 5.30e-3 | 0.0849 |
| 2 | 0.0724 | 1.56 | 4.52e-3 | 0.0705 |
| 3 | 0.0552 | 0.597 | 4.30e-3 | 0.0413 |
| 5 | 0.0522 | 0.425 | 3.94e-3 | 0.0327 |
| 10 | 0.0487 | 0.425 | 3.66e-3 | 0.0307 |

### 6.5 Findings

1. Away from the meal jumps, every equation is satisfied to 0.07% to 0.21% of the RMS of its own
   right-hand side (normalised residual 7.0e-4 to 2.1e-3).
2. Residuals are of the same size at collocation points and at unseen points for Ip, Ii and
   h1 to h3 (differences ≤ 4%). For G, the unseen RMS (0.201 mg/min) is 3× the collocation RMS
   (0.066 mg/min); the excess comes from 1 to 3 min next to the meals (with ±3 min excluded it
   drops to 0.055 mg/min, below the collocation value).
3. Within ±1 min of a meal the G residual is of order m_j k (RMS 88.9 mg/min, max 203.5 mg/min,
   normalised 0.94): the smooth network cannot represent the derivative jump. The h3 and Ip
   residuals also rise there (normalised 2.3e-2 and 3.1e-2) through the coupling.
4. At the collocation points, mean r² per equation (2.83e-5, 3.36e-6, 4.31e-3, 3.89e-6, 2.27e-6,
   5.04e-6) reproduces the final logged training values in `history.json`
   (2.8e-5, 3.4e-6, 4.3e-3, 3.9e-6, 2.3e-6, 5.0e-6); weighted by w_s these are 2.3e-6 to 4.3e-5.

### 6.6 Does low residual mean low error?

Over 60 bins of 30 min (unseen times, |t − t_j| > 1 min), the Spearman rank correlation between
the bin RMS residual and the bin RMS error is 0.58 (Ip), 0.63 (Ii), 0.63 (G), 0.69 (h1),
0.22 (h2), 0.48 (h3): moderate and positive, weakest for h2 (fig7). The correlation with the
cumulative integral of |r| up to the bin is negative or weak (−0.48 to +0.19), so errors do not
simply accumulate along time. This is consistent with the global (all-times-at-once) training:
each error is pinned by the residual in its neighbourhood and by the initial condition, not
propagated forward as in a time-stepping solver.

Conclusion: low residuals coincide with low errors here, and the one large local error (G at
the meals) is quantitatively explained by the local residual integral (§5.7 item 3). The residual
is a useful diagnostic but not a bound: a small residual everywhere does not by itself bound the
error, because the error also depends on how the ODE propagates perturbations. Here the
perturbation created at each meal did not grow: the G error returned to a few mg within about
2 min (fig6), and the stability properties of the model were not analysed further.

## 7. Figures (PNG and vector PDF, `results/validation/forward/figures/`)

| File | Content |
|---|---|
| fig1_states_reference_vs_sbinn | all six states, reference vs SBINN, meals marked |
| fig2_pointwise_abs_error | \|error\|(t), log scale, dense grid |
| fig3_error_by_subset | relative L2 per state for the five evaluation subsets |
| fig4_ode_residuals | \|r_s(t)\| at unseen times, meal window highlighted |
| fig5_solver_convergence | tolerance refinement and work-precision for DOP853, Radau, LSODA |
| fig6_meal_windows_glucose | G and \|error\| in [t_j − 30, t_j + 60] for each meal |
| fig7_residual_vs_error | bin RMS residual vs bin RMS error, Spearman rho |

Existing figures in `results/forward_ic/` were not modified.

## 8. Tests

`tests/test_forward_validation.py` adds 14 tests (reference agreement and convergence, exact
IC, meal restart and jump size, physiological range, state ordering, feature and output
transforms, meal input including H(0) = 1/2, residual of the exact solution, residual-metric and
state-metric definitions, unseen-set disjointness, no forward supervision, forward artefacts).
Full suite: **22 passed** in 3.9 s (8 existing + 14 new), run with
`PYTHONPATH=src .venv/bin/python -m pytest -q -p no:cacheprovider`.

## 9. Limitations

1. One forward run (seed 0). Seed-to-seed variability is unknown (see FORWARD_REPRODUCIBILITY.md
   for the proposed two extra runs).
2. The forward run used a learning-rate schedule and output scaling chosen with knowledge of the
   solution's magnitudes; it is a demonstration that the SBINN can represent and learn the
   dynamics from the equations, not a blind solver benchmark.
3. Error at meal times is limited by the smooth network; a feature or output term with a kink at
   t_j (e.g. max(0, t − t_j)) would remove it, but that is a methodological change.
4. All checks are on synthetic data from the same model (no model-form error).
5. No temporal extrapolation capability.
