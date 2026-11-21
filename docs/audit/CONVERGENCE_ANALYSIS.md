# Convergence analysis

Sections 1 and 2 were written on 2026-11-17 at 21:08 CET (file creation time 21:08:50; the
number corrections in §1 at 21:09 changed no criterion), **before** any extension
iteration was run or the extension code was written. Sections 3 and later were added after the
extension.

## 1. Diagnostics at 600,000 stage-2 iterations (all four Milestone 3 runs)

Tool: `scripts/convergence_diagnostics.py` (run in the new environment). Output:
`results/validation/identifiability/convergence_600k/` (`convergence_report.json`,
`windows_<run>.csv`). History is logged every 1,000 iterations. Gradient norms were not logged
during training; they are computed at the four stage-2 checkpoints that exist per run (585k,
590k, 595k, 600k).

| Run | Max $\lvert\Delta\theta\rvert/\lvert\theta\rvert$ over 550k→600k | Parameter | Params > 1% drift | Loss trend over 50k (95% CI) | Data-loss trend (95% CI) | $\lVert\partial\mathcal{L}/\partial\ln\boldsymbol{\theta}\rVert_2$ at 585k / 590k / 595k / 600k | G RMSE at obs [mg] at the 4 checkpoints | Near bound |
|---|---|---|---|---|---|---|---|---|
| A | 7.1% | $t_p$ | 12 of 17 | $`-32\%`$ ($`-78\%`$, +109%) | $`-30\%`$ ($`-79\%`$, +132%) | 0.55 / 3.9 / 0.95 / 2.4 | 0.54 / 2.04 / 0.57 / 1.20 | none |
| B | 9.5% | $t_p$ | 12 of 17 | $`-17\%`$ ($`-69\%`$, +125%) | $`-11\%`$ ($`-69\%`$, +158%) | 1.67 / 0.15 / 0.24 / 0.80 | 2.08 / 0.46 / 0.60 / 0.70 | none |
| C | 5.8% | $R_m$ | 6 of 17 | $`-24\%`$ ($`-74\%`$, +121%) | $`-20\%`$ ($`-77\%`$, +178%) | 0.41 / 0.13 / 0.72 / 0.70 | 0.69 / 0.45 / 0.78 / 0.68 | $t_p$ (upper) |
| D | 12.5% | $t_i$ | 10 of 20 | $`-35\%`$ ($`-75\%`$, +70%) | $`-41\%`$ ($`-82\%`$, +90%) | 3.2 / 2.1 / 0.61 / 0.21 | 1.76 / 1.32 / 1.88 / 0.42 | $t_p$ (upper) |

Observations:

1. **The parameters are not converged.** All four runs change at least one parameter by
   5.8% to 12.5% over the last 50k iterations, and 6 to 12 parameters change by more than 1%.
2. **The losses carry almost no convergence information at this sampling.** The logged data and
   total losses jitter by a factor of about 3 (standard deviation of log-loss 1.03 to 1.35 after
   removing a linear trend over 500k to 600k). Two 50-point block medians differ by 68% to 104%
   (95th percentile) from noise alone. The fitted 50k trends are negative ($`-11\%`$ to $`-41\%`$) but not
   statistically distinguishable from zero. **A "stable" loss here does not imply converged
   parameters.**
3. Gradient norms and the glucose fit at checkpoints 5,000 iterations apart vary by factors of
   1.7 to 15, with no monotone pattern: Adam at the constant learning rate $10^{-3}$ keeps the network in an
   oscillating regime, while the bounded parameters move smoothly.
4. Optimiser convergence and parameter accuracy are different questions: run A, which started
   at the truth, is not converged either, and its parameters were still moving.

## 2. Pre-registered convergence criterion and extension rule

Evaluated on the 50,000-iteration window ending at the latest stage-2 iteration, with history at
1,000-iteration resolution. All quantities can be computed without knowing the truth.

| ID | Quantity | Threshold | Justification |
|---|---|---|---|
| **PC** (primary) | $\max_j\lvert\theta_j^{(n)}-\theta_j^{(n-50{,}000)}\rvert/\lvert\theta_j^{(n)}\rvert$ | $`\le 1\%`$ | The observed drift is 5.8% to 12.5% per 50k. 1% is an order of magnitude lower, below the inter-run spread of most recovered parameters, and well below the 10% accuracy scale used to describe recovery. Parameter trajectories are smooth (no jitter at 1k resolution), so 1% is measurable. Dimensionless, so units do not matter. |
| **OC** | log-linear OLS trend of the weighted total loss over the window | 95% CI contains 0 | A fixed threshold is not attainable with the measured jitter. This is a necessary but weak condition (low power), never sufficient on its own. |
| **GC** | the same test for the glucose data loss (MSE at the 362 observations) | 95% CI contains 0 | as OC |
| Supplementary (not thresholded) | gradient norms w.r.t. log-parameters and network weights; glucose RMSE and latent-state errors at checkpoints | trend reported | Latent errors need the truth, so they cannot define convergence; gradient norms oscillate. |

**Converged ⇔ PC ∧ OC ∧ GC.**

**Extension rule (Experiment B only, run `m3B_t1_random_s0` = restart of `inv_t1_random_s0`).**
Block 1 continues B from its 600k final checkpoint to 700k stage-2 iterations, with identical
settings (learning rate, weights, architecture, bounds, data, seed, threads). After block 1:

* if converged: stop;
* else block 2 (to 800k, the approved maximum) runs only if block 1 made **meaningful progress**:
  the PC quantity for the window ending at 700k is $`\le 70\%`$ of its value at 600k (9.53% × 0.7 = 6.67%),
  **or** the number of parameters with more than 1% drift has fallen by at least 3 (from 12 to $\le 9$);
* otherwise stop and report.

The 600k checkpoint and its metrics are kept unchanged as a separate evaluation point. The
extension writes to a new run directory.

## 3. Controlled extension of Experiment B (added after the extension)

Mechanism: `TrainConfig.extend_from` continues a finished run's final checkpoint (full model,
parameter, Adam and RNG state) to a larger `stage2_iters` in a new run directory; all other
settings must be identical (fingerprint check; only `stage2_iters` and the source hashes may
differ, and the source change is logged). Validation before use: 4 unit tests and a
production-size check (200 + 250 extended to 200 + 400 is bitwise identical to an uninterrupted
200 + 400 run; `results/validation/checkpoint/recovery_report_m4.json`), plus a bitwise
re-check of equivalence with the `cb047fc` trainer. The extension also logs gradient norms (read
only; shown not to change training).

| Block | Command | Start | End | Training time | Environment |
|---|---|---|---|---|---|
| 1 | `scripts/launch_m4_extension.sh 1` → `m4B_ext700k` | 21:12:02 | 21:22:56 | 654 s | `~/.virtualenvs/sbinn-ultradian-endocrine` |
| 2 | `scripts/launch_m4_extension.sh 2` → `m4B_ext800k` | 01:30:29 | 02:05:13 | 2,084 s (heavy load from another session) | same |

Both blocks re-logged their starting iteration with values identical to the source run's last
line (e.g. 600,000: data $4.831\times 10^{-1}$, ode $3.4\times 10^{-5}$ ...). The source checkpoints are unchanged
(SHA-256 verified after both blocks): `runs/m3B_t1_random_s0/checkpoints/ckpt_final.pt` (600k) and
`runs/m4B_ext700k/checkpoints/ckpt_final.pt` (700k) remain separate evaluation points.

### Criterion after each block (`convergence_700k/`, `convergence_800k/`)

| Window ending at | Max $\lvert\Delta\theta\rvert/\lvert\theta\rvert$ over 50k | Parameter | Params > 1% | PC | OC | GC | Converged |
|---|---|---|---|---|---|---|---|
| 600k | 9.53% | $t_p$ | 12 | no | yes | yes | no |
| 650k | 5.50% | $t_p$ | 12 | | | | |
| 700k | 2.56% | $t_p$ | 7 | no | yes | yes | no |
| 750k | 1.43% | $C_4$ | 4 | | | | |
| 800k | **0.87%** | $C_4$ | **0** | **yes** | yes | yes | **yes** |

Progress rule after block 1: PC ratio 2.56/9.53 = 0.27 $\le 0.70$ and $12 \to 7$ parameters above 1%
(drop of 5 $\ge 3$): block 2 authorised. **After block 2, B meets the pre-registered criterion.**

Gradient norms (w.r.t. ln $\theta$) at the checkpoints 585k/590k/595k/600k: 1.67, 0.15, 0.24, 0.80;
685k–700k: 1.63, 0.76, 1.35, 1.48; 785k–800k: 2.04, 1.77, 2.24, 0.17. No decreasing trend: they
are dominated by the Adam oscillation of the network at the constant learning rate, while the
parameters converge (smooth trajectories). Gradient norms are therefore not a usable convergence
signal here.

## 4. Effect of the extension (`results/validation/identifiability/extension_eval/`)

Same evaluation code as Milestone 3 (`scripts/evaluate_inverse.py --runs ... --out ...`); the
600k row reproduces the Milestone 3 values of B exactly.

| Quantity | 600k | 700k | 800k |
|---|---|---|---|
| Median parameter error | 4.4% | 1.6% | **0.7%** |
| Parameters within 10% / within 3% | 13 / 5 of 17 | 16 / 12 | 16 / 16 |
| $C_2$ | 34.73 ($`-75.9\%`$) | 34.68 | 34.65 ($`-75.9\%`$) |
| $t_p$ | 6.713 (+11.9%) | 6.204 (+3.4%) | 6.094 (+1.6%) |
| Latent states, unseen rel $L^2$ (max, $I_p$) | $3.7\times 10^{-2}$ | $1.4\times 10^{-2}$ | **$7.8\times 10^{-3}$** |
| Glucose, unseen rel $L^2$ | $1.5\times 10^{-4}$ | $1.6\times 10^{-4}$ | $1.3\times 10^{-4}$ |
| Glucose RMSE at observations [mg] | 0.70 | 1.02 | 0.65 |
| ODE residual, max normalised RMS (inferred params) | $4.6\times 10^{-3}$ | $3.2\times 10^{-3}$ | $3.1\times 10^{-3}$ |
| Forecast from $x(1799)$, G rel $L^2$ after the meal | $4.9\times 10^{-3}$ | $1.8\times 10^{-3}$ | **$7.8\times 10^{-4}$** |
| Forecast, worst state after the meal | $2.6\times 10^{-2}$ | $1.0\times 10^{-2}$ | $5.8\times 10^{-3}$ |
| Re-simulation from $x(0)$, G rel $L^2$ on [0, 1799] | $1.0\times 10^{-3}$ | $3.1\times 10^{-4}$ | $1.5\times 10^{-4}$ |

The extension improved parameter recovery (all parameters except $C_2$), latent-state reconstruction
(4.8×), ODE residuals and forecasting (6× for glucose). The glucose fit did not improve: it was
already at the level set by the network's oscillation (0.65 to 1.0 mg RMSE varies between
checkpoints). **$C_2$ did not move ($34.73 \to 34.65$).**

Parameters per iteration count: `extension_eval/parameter_comparison.csv`.

## 5. Conclusions on convergence

1. At 600k (the locked protocol) training had not converged by the pre-registered criterion; the
   Milestone 3 parameter values are snapshots on a path that continues toward the truth.
2. With 200k more iterations, run B converged by that criterion. 16 of 17 parameters then lie
   within 2.8% of the truth (median 0.7%).
3. The remaining error is $C_2$, which converged (drift < 0.1% per 50k) to a wrong value.
4. A stable loss was observed throughout, including at 600k when parameters were still moving by
   9.5% per 50k: loss stability was not evidence of parameter convergence in these runs.
5. Only run B was extended (as authorised). Runs A, C and D remain at 600k and unconverged; no
   conclusion about them beyond Milestone 3 is drawn.
