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
| Initial state | $x(0)$ = [36, 44, 11000, 0, 0, 0] imposed exactly by the output transform | `x0` buffer; $\hat x(0)-x(0)=0$ for all states |
| Terminal state $x(1799)$ | **not used**: no `x1` buffer; `ic` mode has no terminal term | checkpoint keys `x0`, `scale` only |
| Interior reference trajectories | **not used** as targets; the reference is computed only after training, for the summary | code path; test with `simulate` patched out |
| Forcing | meal times, amounts and k known (training meals only; 2000-min meal never used) | `MEAL_T_TRAIN` |
| Unused file | `results/forward_ic/glucose_observations.csv` was written by the runner but is **not read** in the forward branch | `run_experiment.py`: `data_kw = {}` |
| Misleading config fields | `params: test1`, `init: center`, `stage1: 10000`, `n_obs: 360`, `w_data` appear in `config.json` but are ignored for the forward problem | `run_experiment.py` forward branch |

**Reference-derived information that was used (disclosed):**

1. **Output scale** $\boldsymbol{\gamma}=[100,100,3000,100,100,100]$. These magnitudes were chosen by the
   author after seeing the simulated solution ($G-G(0)$ spans about $-2{,}700$ to $+11{,}400$ mg; insulin
   states reach about 600 mU). This is order-of-magnitude information, analogous to the paper's
   rule of scaling outputs by the mean magnitude of the solution, which also needs a solution
   estimate.
2. **Feature frequencies** $\sin(\ell\cdot 0.01t)$ for $\ell=1,\ldots,5$, taken from the paper/reference code, where
   they were chosen from the observed periodicity of the dynamics.
3. **Time constant of the initial-condition factor** $\tau=10$ min: chosen a priori, not tuned.
4. **Learning-rate schedule** (halve every 50,000 iterations): fixed at launch, not tuned on the
   reference.

No hyper-parameter was tuned against the reference solution (one forward run only).

## 3. Metric definitions

For a state $x_s$, prediction $\hat x_s$ and evaluation times $t_i$ for $i=1,\ldots,N$:

| Metric | Definition |
|---|---|
| Relative $L^2$ | $\lVert\hat x-x\rVert_2/\lVert x\rVert_2$ over the N points |
| RMSE | $\sqrt{N^{-1}\sum_i(\hat x_i-x_i)^2}$ |
| NRMSE | $\mathrm{RMSE}/(\max x-\min x)$, max and min of the reference over the full training domain (same denominator for every subset) |
| MAE | $N^{-1}\sum_i\lvert\hat x_i-x_i\rvert$ |
| Max AE | $\max_i\lvert\hat x_i-x_i\rvert$ |
| IC error | $\lvert\hat x(0)-x(0)\rvert$ |
| Residual (physical) | $r_s(t)=\mathrm{d}\hat x_s/\mathrm{d}t-f_s(\hat{\mathbf{x}}(t),t;\boldsymbol{\theta})$, with $\mathrm{d}\hat{\mathbf{x}}/\mathrm{d}t$ computed by forward-mode AD, float32 |
| Normalised residual | $\operatorname{RMS}(r_s)/\operatorname{RMS}(f_s(\mathbf{x}(t),t;\boldsymbol{\theta}))$, the denominator over the reference on the full domain: G 94.55 mg/min, $I_p$ 2.917, $I_i$ 2.572, $h_1$ 2.071, $h_2$ 1.580, $h_3$ 1.274 mU/min |
| Training-units residual | $\lambda_s\operatorname{mean}(r_s^2)$ with $(\lambda_1,\ldots,\lambda_6)=(1,1,0.01,1,1,1)$, i.e. the quantity in the training loss |

Reference: DOP853, rtol $10^{-13}$ (FORWARD_NUMERICAL_REFERENCE.md), accurate to about $5\times 10^{-12}$ relative.

## 4. Evaluation sets

| Set | Definition | N |
|---|---|---|
| collocation | $t = 0$, 1, ..., 1799 (the training collocation points; the original `rel_l2` in `summary.json` used this set) | 1,800 |
| unseen_interior | dense grid dt = 0.1 min on [0, 1799] minus all integers, plus 2,000 uniform random times (seed 0) minus integers | 18,191 |
| unseen_near_meals | unseen times with $t_j-30\le t\le t_j+60$ for a meal $t_j$ | 2,724 |
| unseen_away_from_meals | the remaining unseen times | 15,467 |
| full_domain | dense grid plus random times (includes collocation points) | 19,991 |
| temporal_extrapolation_1799_2000 | $1799.1 \le t < 2000$, dt = 0.1, outside the training window | 2,010 |

Unseen interior times are **interpolation** inside the training window, not extrapolation.
The forward problem has no observation times, so "unseen" means "not a collocation point".

## 5. State-wise errors

IC error is exactly 0 for all six states (imposed by construction, not learned).

### 5.1 Collocation times (original evaluation grid)

| State | Unit | N | rel $L^2$ | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU | 1800 | $1.78\times 10^{-4}$ | $1.48\times 10^{-2}$ | $4.38\times 10^{-5}$ | $1.02\times 10^{-2}$ | $1.17\times 10^{-1}$ |
| $I_i$ | mU | 1800 | $8.76\times 10^{-5}$ | $1.51\times 10^{-2}$ | $3.60\times 10^{-5}$ | $1.16\times 10^{-2}$ | $5.14\times 10^{-2}$ |
| G | mg | 1800 | $2.64\times 10^{-4}$ | $2.96\times 10^{0}$ | $2.83\times 10^{-4}$ | $4.88\times 10^{-1}$ | $7.92\times 10^{1}$ |
| $h_1$ | mU | 1800 | $1.36\times 10^{-4}$ | $1.08\times 10^{-2}$ | $3.67\times 10^{-5}$ | $8.46\times 10^{-3}$ | $4.03\times 10^{-2}$ |
| $h_2$ | mU | 1800 | $1.27\times 10^{-4}$ | $9.71\times 10^{-3}$ | $3.93\times 10^{-5}$ | $7.98\times 10^{-3}$ | $3.27\times 10^{-2}$ |
| $h_3$ | mU | 1800 | $1.47\times 10^{-4}$ | $1.10\times 10^{-2}$ | $5.04\times 10^{-5}$ | $8.13\times 10^{-3}$ | $4.77\times 10^{-2}$ |


### 5.2 Unseen interior times

| State | Unit | N | rel $L^2$ | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU | 18191 | $1.79\times 10^{-4}$ | $1.48\times 10^{-2}$ | $4.40\times 10^{-5}$ | $1.03\times 10^{-2}$ | $1.16\times 10^{-1}$ |
| $I_i$ | mU | 18191 | $8.74\times 10^{-5}$ | $1.51\times 10^{-2}$ | $3.59\times 10^{-5}$ | $1.15\times 10^{-2}$ | $5.15\times 10^{-2}$ |
| G | mg | 18191 | $1.26\times 10^{-4}$ | $1.42\times 10^{0}$ | $1.35\times 10^{-4}$ | $4.15\times 10^{-1}$ | $5.66\times 10^{1}$ |
| $h_1$ | mU | 18191 | $1.36\times 10^{-4}$ | $1.07\times 10^{-2}$ | $3.66\times 10^{-5}$ | $8.44\times 10^{-3}$ | $4.11\times 10^{-2}$ |
| $h_2$ | mU | 18191 | $1.27\times 10^{-4}$ | $9.69\times 10^{-3}$ | $3.92\times 10^{-5}$ | $7.96\times 10^{-3}$ | $3.27\times 10^{-2}$ |
| $h_3$ | mU | 18191 | $1.48\times 10^{-4}$ | $1.10\times 10^{-2}$ | $5.04\times 10^{-5}$ | $8.14\times 10^{-3}$ | $4.79\times 10^{-2}$ |


### 5.3 Unseen times near meals ($[t_j-30,t_j+60]$)

| State | Unit | N | rel $L^2$ | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU | 2724 | $1.96\times 10^{-4}$ | $3.19\times 10^{-2}$ | $9.46\times 10^{-5}$ | $2.39\times 10^{-2}$ | $1.16\times 10^{-1}$ |
| $I_i$ | mU | 2724 | $9.09\times 10^{-5}$ | $2.33\times 10^{-2}$ | $5.54\times 10^{-5}$ | $2.06\times 10^{-2}$ | $5.15\times 10^{-2}$ |
| G | mg | 2724 | $2.62\times 10^{-4}$ | $3.54\times 10^{0}$ | $3.38\times 10^{-4}$ | $1.14\times 10^{0}$ | $5.66\times 10^{1}$ |
| $h_1$ | mU | 2724 | $1.17\times 10^{-4}$ | $1.69\times 10^{-2}$ | $5.76\times 10^{-5}$ | $1.48\times 10^{-2}$ | $4.11\times 10^{-2}$ |
| $h_2$ | mU | 2724 | $1.23\times 10^{-4}$ | $1.52\times 10^{-2}$ | $6.13\times 10^{-5}$ | $1.27\times 10^{-2}$ | $3.27\times 10^{-2}$ |
| $h_3$ | mU | 2724 | $1.95\times 10^{-4}$ | $1.95\times 10^{-2}$ | $8.93\times 10^{-5}$ | $1.61\times 10^{-2}$ | $4.79\times 10^{-2}$ |


### 5.4 Unseen times away from meals

| State | Unit | N | rel $L^2$ | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU | 15467 | $1.53\times 10^{-4}$ | $8.94\times 10^{-3}$ | $2.65\times 10^{-5}$ | $7.88\times 10^{-3}$ | $2.81\times 10^{-2}$ |
| $I_i$ | mU | 15467 | $8.56\times 10^{-5}$ | $1.31\times 10^{-2}$ | $3.12\times 10^{-5}$ | $9.92\times 10^{-3}$ | $3.85\times 10^{-2}$ |
| G | mg | 15467 | $3.64\times 10^{-5}$ | $3.92\times 10^{-1}$ | $3.75\times 10^{-5}$ | $2.87\times 10^{-1}$ | $1.82\times 10^{0}$ |
| $h_1$ | mU | 15467 | $1.53\times 10^{-4}$ | $9.23\times 10^{-3}$ | $3.15\times 10^{-5}$ | $7.32\times 10^{-3}$ | $3.09\times 10^{-2}$ |
| $h_2$ | mU | 15467 | $1.29\times 10^{-4}$ | $8.37\times 10^{-3}$ | $3.39\times 10^{-5}$ | $7.11\times 10^{-3}$ | $2.43\times 10^{-2}$ |
| $h_3$ | mU | 15467 | $1.26\times 10^{-4}$ | $8.71\times 10^{-3}$ | $3.98\times 10^{-5}$ | $6.75\times 10^{-3}$ | $3.14\times 10^{-2}$ |


### 5.5 Full training domain

| State | Unit | N | rel $L^2$ | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU | 19991 | $1.79\times 10^{-4}$ | $1.48\times 10^{-2}$ | $4.40\times 10^{-5}$ | $1.03\times 10^{-2}$ | $1.17\times 10^{-1}$ |
| $I_i$ | mU | 19991 | $8.74\times 10^{-5}$ | $1.51\times 10^{-2}$ | $3.59\times 10^{-5}$ | $1.15\times 10^{-2}$ | $5.15\times 10^{-2}$ |
| G | mg | 19991 | $1.44\times 10^{-4}$ | $1.62\times 10^{0}$ | $1.55\times 10^{-4}$ | $4.22\times 10^{-1}$ | $7.92\times 10^{1}$ |
| $h_1$ | mU | 19991 | $1.36\times 10^{-4}$ | $1.07\times 10^{-2}$ | $3.66\times 10^{-5}$ | $8.44\times 10^{-3}$ | $4.11\times 10^{-2}$ |
| $h_2$ | mU | 19991 | $1.27\times 10^{-4}$ | $9.69\times 10^{-3}$ | $3.92\times 10^{-5}$ | $7.96\times 10^{-3}$ | $3.27\times 10^{-2}$ |
| $h_3$ | mU | 19991 | $1.48\times 10^{-4}$ | $1.10\times 10^{-2}$ | $5.04\times 10^{-5}$ | $8.14\times 10^{-3}$ | $4.79\times 10^{-2}$ |


### 5.6 Temporal extrapolation, $1799 < t < 2000$ (reported separately)

Forcing available to the model: the three training meals (no meal occurs in this window). The
network was never trained beyond $t = 1799$.

| State | Unit | N | rel $L^2$ | RMSE | NRMSE | MAE | max AE |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU | 2010 | $5.49\times 10^{-1}$ | $2.72\times 10^{1}$ | $8.05\times 10^{-2}$ | $2.12\times 10^{1}$ | $4.59\times 10^{1}$ |
| $I_i$ | mU | 2010 | $2.10\times 10^{-1}$ | $2.47\times 10^{1}$ | $5.87\times 10^{-2}$ | $2.12\times 10^{1}$ | $3.40\times 10^{1}$ |
| G | mg | 2010 | $1.67\times 10^{-1}$ | $1.78\times 10^{3}$ | $1.69\times 10^{-1}$ | $1.31\times 10^{3}$ | $3.22\times 10^{3}$ |
| $h_1$ | mU | 2010 | $3.99\times 10^{-1}$ | $1.97\times 10^{1}$ | $6.73\times 10^{-2}$ | $1.55\times 10^{1}$ | $4.13\times 10^{1}$ |
| $h_2$ | mU | 2010 | $2.71\times 10^{-1}$ | $1.34\times 10^{1}$ | $5.44\times 10^{-2}$ | $1.03\times 10^{1}$ | $2.66\times 10^{1}$ |
| $h_3$ | mU | 2010 | $2.06\times 10^{-1}$ | $1.02\times 10^{1}$ | $4.67\times 10^{-2}$ | $8.58\times 10^{0}$ | $1.75\times 10^{1}$ |


### 5.7 Interpretation

1. **Interpolation is as accurate as the collocation fit.** For $I_p$, $I_i$, $h_1$, $h_2$, $h_3$, relative $L^2$
   on unseen interior times equals the collocation value to within 1% (e.g. $I_p$ $1.79\times 10^{-4}$ vs
   $1.78\times 10^{-4}$). There is no sign of overfitting to collocation points.
2. **G is dominated by the meal kinks.** G's relative $L^2$ is $2.6\times 10^{-4}$ on collocation times but $3.6\times 10^{-5}$
   on unseen times away from meals. The largest G error, 79.2 mg (0.75% of G), is at
   $t = 300.0$ exactly, a meal time and a collocation point. Errors at the other meals are
   58.3 mg ($t = 650$) and 74.8 mg ($t = 1100$). G's true derivative jumps by $m_j k$ there, while the
   network is smooth (swish), so it rounds the corner over about $\pm 1$ min.
3. **Error budget at the kinks (verified).** Since $\mathrm{d}e/\mathrm{d}t=r+[f(\hat x)-f(x)]$, the change of the
   G error over $[t_j-3,t_j]$ should equal $\int r_G\thinspace\mathrm{d}t$ when the residual dominates:

   | Meal | $\int r_G\thinspace\mathrm{d}t$ over $[t_j-3,t_j]$ | $e_G(t_j)-e_G(t_j-3)$ | $e_G(t_j)$ |
   |---|---|---|---|
   | 300 | 78.9 mg | 78.7 mg | 79.2 mg |
   | 650 | 59.7 mg | 59.2 mg | 58.3 mg |
   | 1100 | 75.4 mg | 75.1 mg | 74.8 mg |

   (`meal_kink_error_budget.csv`.) The local G error at each meal is explained by the residual
   in the smoothing interval. After the meal, the error falls back to a few mg within about 2 min (fig6).
4. **Largest errors of the other states** (full domain): $I_p$ 0.117 mU at $t = 651.0$ (1 min after
   a meal), $I_i$ 0.051 mU at $t = 308.1$, $h_1$ 0.041 mU at $t = 309.5$, $h_3$ 0.048 mU at $t = 325.2$, $h_2$
   0.033 mU at $t = 1149.8$. All lie inside the meal windows $[t_j-30,t_j+60]$; each is at most 0.035% of
   that state's range over the training window ($I_p$: 0.117 / 337 mU).
5. **No temporal extrapolation.** Beyond the training window the error grows to 17% to 55%
   relative $L^2$ within 200 min. The network is a surrogate of the trajectory on [0, 1799] only;
   forecasting requires re-solving the ODE (as done for the inverse problem) or training on a
   longer window.

## 6. Governing-equation residuals

Physical units, evaluated by forward-mode AD at unseen times and, for comparison, at the
collocation points. The meal-jump window $\lvert t-t_j\rvert$ $\le 1$ min is reported separately; this
half-width was chosen from the residual profile ($\lvert r_G\rvert$ $\approx 200$ mg/min at $\pm 0.1$ min, $\approx 55$ at
$\pm 0.5$ min, below 0.5 beyond $\pm 1$ min).

### 6.1 Unseen times, $\lvert t-t_j\rvert > 1$ min
| Equation | Unit | N | RMS | mean abs | max abs | RMS / RMS(f) | $\lambda_s\operatorname{mean}(r_s^2)$ |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU/min | 18132 | $5.30\times 10^{-3}$ | $2.99\times 10^{-3}$ | $8.49\times 10^{-2}$ | $1.82\times 10^{-3}$ | $2.81\times 10^{-5}$ |
| $I_i$ | mU/min | 18132 | $1.81\times 10^{-3}$ | $1.35\times 10^{-3}$ | $1.08\times 10^{-2}$ | $7.04\times 10^{-4}$ | $3.28\times 10^{-6}$ |
| G | mg/min | 18132 | $2.01\times 10^{-1}$ | $4.15\times 10^{-2}$ | $6.63\times 10^{0}$ | $2.13\times 10^{-3}$ | $4.05\times 10^{-4}$ |
| $h_1$ | mU/min | 18132 | $1.92\times 10^{-3}$ | $1.42\times 10^{-3}$ | $1.59\times 10^{-2}$ | $9.27\times 10^{-4}$ | $3.68\times 10^{-6}$ |
| $h_2$ | mU/min | 18132 | $1.50\times 10^{-3}$ | $1.19\times 10^{-3}$ | $9.39\times 10^{-3}$ | $9.47\times 10^{-4}$ | $2.24\times 10^{-6}$ |
| $h_3$ | mU/min | 18132 | $2.22\times 10^{-3}$ | $1.55\times 10^{-3}$ | $3.28\times 10^{-2}$ | $1.74\times 10^{-3}$ | $4.92\times 10^{-6}$ |

### 6.2 Unseen times, $\lvert t-t_j\rvert \le 1$ min
| Equation | Unit | N | RMS | mean abs | max abs | RMS / RMS(f) | $\lambda_s\operatorname{mean}(r_s^2)$ |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU/min | 59 | $9.12\times 10^{-2}$ | $7.84\times 10^{-2}$ | $1.83\times 10^{-1}$ | $3.13\times 10^{-2}$ | $8.33\times 10^{-3}$ |
| $I_i$ | mU/min | 59 | $6.95\times 10^{-3}$ | $5.66\times 10^{-3}$ | $1.74\times 10^{-2}$ | $2.70\times 10^{-3}$ | $4.83\times 10^{-5}$ |
| G | mg/min | 59 | $8.89\times 10^{1}$ | $6.90\times 10^{1}$ | $2.03\times 10^{2}$ | $9.41\times 10^{-1}$ | $7.91\times 10^{1}$ |
| $h_1$ | mU/min | 59 | $6.08\times 10^{-3}$ | $4.22\times 10^{-3}$ | $1.69\times 10^{-2}$ | $2.94\times 10^{-3}$ | $3.70\times 10^{-5}$ |
| $h_2$ | mU/min | 59 | $4.62\times 10^{-3}$ | $3.32\times 10^{-3}$ | $1.04\times 10^{-2}$ | $2.93\times 10^{-3}$ | $2.14\times 10^{-5}$ |
| $h_3$ | mU/min | 59 | $2.95\times 10^{-2}$ | $2.53\times 10^{-2}$ | $6.17\times 10^{-2}$ | $2.31\times 10^{-2}$ | $8.68\times 10^{-4}$ |

### 6.3 Collocation points (training locations)
| Equation | Unit | N | RMS | mean abs | max abs | RMS / RMS(f) | $\lambda_s\operatorname{mean}(r_s^2)$ |
|---|---|---|---|---|---|---|---|
| $I_p$ | mU/min | 1800 | $5.32\times 10^{-3}$ | $3.04\times 10^{-3}$ | $7.74\times 10^{-2}$ | $1.82\times 10^{-3}$ | $2.83\times 10^{-5}$ |
| $I_i$ | mU/min | 1800 | $1.83\times 10^{-3}$ | $1.36\times 10^{-3}$ | $8.78\times 10^{-3}$ | $7.13\times 10^{-4}$ | $3.36\times 10^{-6}$ |
| G | mg/min | 1800 | $6.56\times 10^{-2}$ | $3.33\times 10^{-2}$ | $8.18\times 10^{-1}$ | $6.94\times 10^{-4}$ | $4.31\times 10^{-5}$ |
| $h_1$ | mU/min | 1800 | $1.97\times 10^{-3}$ | $1.43\times 10^{-3}$ | $1.72\times 10^{-2}$ | $9.53\times 10^{-4}$ | $3.89\times 10^{-6}$ |
| $h_2$ | mU/min | 1800 | $1.51\times 10^{-3}$ | $1.19\times 10^{-3}$ | $8.11\times 10^{-3}$ | $9.53\times 10^{-4}$ | $2.27\times 10^{-6}$ |
| $h_3$ | mU/min | 1800 | $2.25\times 10^{-3}$ | $1.57\times 10^{-3}$ | $2.84\times 10^{-2}$ | $1.76\times 10^{-3}$ | $5.04\times 10^{-6}$ |

### 6.4 Sensitivity to the excluded meal window (G and $I_p$; all states in `residual_meal_window_sensitivity.csv`)

| Excluded half-width [min] | RMS $r_G$ [mg/min] | max $\lvert r_G\rvert$ | RMS $r_Ip$ [mU/min] | max $\lvert r_{I_p}\rvert$ |
|---|---|---|---|---|
| 0 | 5.07 | 203.5 | $7.42\times 10^{-3}$ | 0.183 |
| 0.5 | 0.971 | 51.8 | $6.23\times 10^{-3}$ | 0.171 |
| 1 | 0.201 | 6.63 | $5.30\times 10^{-3}$ | 0.0849 |
| 2 | 0.0724 | 1.56 | $4.52\times 10^{-3}$ | 0.0705 |
| 3 | 0.0552 | 0.597 | $4.30\times 10^{-3}$ | 0.0413 |
| 5 | 0.0522 | 0.425 | $3.94\times 10^{-3}$ | 0.0327 |
| 10 | 0.0487 | 0.425 | $3.66\times 10^{-3}$ | 0.0307 |

### 6.5 Findings

1. Away from the meal jumps, every equation is satisfied to 0.07% to 0.21% of the RMS of its own
   right-hand side (normalised residual $7.0\times 10^{-4}$ to $2.1\times 10^{-3}$).
2. Residuals are of the same size at collocation points and at unseen points for $I_p$, $I_i$ and
   $h_1$ to $h_3$ (differences $`\le 4\%`$). For G, the unseen RMS (0.201 mg/min) is 3× the collocation RMS
   (0.066 mg/min); the excess comes from 1 to 3 min next to the meals (with $\pm 3$ min excluded it
   drops to 0.055 mg/min, below the collocation value).
3. Within $\pm 1$ min of a meal the G residual is of order $m_j k$ (RMS 88.9 mg/min, max 203.5 mg/min,
   normalised 0.94): the smooth network cannot represent the derivative jump. The $h_3$ and $I_p$
   residuals also rise there (normalised $2.3\times 10^{-2}$ and $3.1\times 10^{-2}$) through the coupling.
4. At the collocation points, mean $r^2$ per equation ($2.83\times 10^{-5}$, $3.36\times 10^{-6}$, $4.31\times 10^{-3}$, $3.89\times 10^{-6}$, $2.27\times 10^{-6}$,
   $5.04\times 10^{-6}$) reproduces the final logged training values in `history.json`
   ($2.8\times 10^{-5}$, $3.4\times 10^{-6}$, $4.3\times 10^{-3}$, $3.9\times 10^{-6}$, $2.3\times 10^{-6}$, $5.0\times 10^{-6}$); weighted by $w_s$ these are $2.3\times 10^{-6}$ to $4.3\times 10^{-5}$.

### 6.6 Does low residual mean low error?

Over 60 bins of 30 min (unseen times, $\lvert t-t_j\rvert > 1$ min), the Spearman rank correlation between
the bin RMS residual and the bin RMS error is 0.58 ($I_p$), 0.63 ($I_i$), 0.63 (G), 0.69 ($h_1$),
0.22 ($h_2$), 0.48 ($h_3$): moderate and positive, weakest for $h_2$ (fig7). The correlation with the
cumulative integral of |r| up to the bin is negative or weak ($-0.48$ to +0.19), so errors do not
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
| fig3_error_by_subset | relative $L^2$ per state for the five evaluation subsets |
| fig4_ode_residuals | $\lvert r_s(t)\rvert$ at unseen times, meal window highlighted |
| fig5_solver_convergence | tolerance refinement and work-precision for DOP853, Radau, LSODA |
| fig6_meal_windows_glucose | G and \|error\| in $[t_j-30,t_j+60]$ for each meal |
| fig7_residual_vs_error | bin RMS residual vs bin RMS error, Spearman rho |

Existing figures in `results/forward_ic/` were not modified.

## 8. Tests

`tests/test_forward_validation.py` adds 14 tests (reference agreement and convergence, exact
IC, meal restart and jump size, physiological range, state ordering, feature and output
transforms, meal input including $H(0)$ = 1/2, residual of the exact solution, residual-metric and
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
   $t_j$ (e.g. $`\max(0,t-t_j)`$) would remove it, but that is a methodological change.
4. All checks are on synthetic data from the same model (no model-form error).
5. No temporal extrapolation capability.
