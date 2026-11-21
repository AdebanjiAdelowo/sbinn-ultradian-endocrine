# Milestone 4: parameter identifiability and convergence

Period: 2026-11-17 21:01 CET (Git state recorded) to 2026-11-21. Supporting reports:
`CONVERGENCE_ANALYSIS.md`, `PARAMETER_SENSITIVITY.md`, `PROFILE_ANALYSIS.md`. Data and figures:
`results/validation/identifiability/`. **All data are synthetic and noise-free.**

Question: do the inaccurate parameter estimates of Milestone 3 come from incomplete
optimisation, weak sensitivity, parameter correlations or genuine identifiability limits?

## 1. Executive summary

* At the locked 600k iterations, **no run had converged**: parameters still moved 5.8% to 12.5%
  per 50k iterations while the loss looked stable.
* Extending only run B (seed 0, random initialisation) by 200k iterations, under a convergence
  criterion fixed in advance, met that criterion at 800k:
  * the median parameter error fell from 4.4% to 0.7%;
  * 16 of 17 parameters ended within 2.8% of the truth;
  * the latent-state error fell 4.8 times and the glucose forecast error 6 times.
* **Most of the Milestone 3 parameter error was an optimisation limitation.**
* **$C_2$ is the exception.** It converged to 34.65 against a truth of 144 ($`-76\%`$).
  * It is the weakest sensitivity direction at the truth, 39 times weaker than any other
    parameter.
  * The uptake term it controls is saturated: $f_2$ is within 0.32% of $U_b$ on the whole trajectory.
  * Its profile is flat (0.16 mg glucose RMSE) for every $C_2$ from the lower bound up to about 72.
  * The terminal-state constraint does not change this.
  * Classification: **supported practical identifiability limitation** for this experimental
    design. No evidence of structural non-identifiability was found.
* Recommendation: **CONDITIONAL GO for Milestone 5** (section 12).

## 2. Safety and preservation

* Git state before any change: `results/validation/identifiability/git_state_before_m4.txt`
  (HEAD `cb047fc`, Milestone 1 to 3 work uncommitted). Nothing committed or pushed.
* Checkpoint integrity before Milestone 4: all A to D checkpoints load and report the expected
  stage and iteration (`checkpoint_integrity_before_m4.json`).
* The 600k and 700k source checkpoints of the extension are unchanged. Their SHA-256 hashes
  were recorded before use and re-verified on 2026-11-21: `m3B_final_sha256_before_extension.txt`,
  `m4B_ext700k_final_sha256.txt`.
* The extension wrote to new run directories (`runs/m4B_ext700k`, `runs/m4B_ext800k`,
  `results/m4B_ext*`). No Milestone 1 to 3 result, log or figure was modified.
* `uv run --active` was not used. Nothing was installed into `/opt/anaconda3`. No Kaggle job, no
  additional seeds, no new full inverse runs.
* The locked inverse protocol (`INVERSE_EXPERIMENT_PROTOCOL.md`) is unchanged. Learning rate,
  loss weights, architecture, bounds and data were identical during the extension; a run
  fingerprint check enforces this.

## 3. Environment isolation

| Item | Result |
|---|---|
| New environment | `~/.virtualenvs/sbinn-ultradian-endocrine` (outside iCloud-synced `~/Documents`), created 2026-11-17 21:02 with uv 0.11.16 from the project `uv.lock` |
| Interpreter | uv-managed CPython 3.12.2 (explicit; old `.venv` used conda-forge CPython 3.12.2), `include-system-site-packages = false` |
| Versions | torch 2.15.0, numpy 2.5.5 in both environments (scipy 1.18.1, matplotlib 3.11.2 in the new one) |
| Imports without `PYTHONPATH` | work (`sbinn_ultradian` resolves to `src/` through the editable install) |
| Test suite | 40 passed (re-run 2026-11-21) |
| Numerical equivalence (`scripts/env_equivalence_check.py`) | bitwise equal in both environments: forward replay 2,000 iterations; inverse stage-1 replay 2,000 iterations; resume 595k → 600k reproduces the final checkpoint (model, parameters, optimiser, history, counters); predictions of the final A to D checkpoints identical between environments (max difference 0.0) |
| Observation period | 2026-11-17 21:02 to 2026-11-21: no `hidden` flag on the new environment's `.pth` files, imports still work. The old `.venv` `.pth` files are still `hidden` |
| Old environment | preserved unchanged (842 MB); new one 836 MB. Removal of the old one is a cleanup candidate pending approval |

The source code was not changed to accommodate the environment.

## 4. Training convergence (all four Milestone 3 runs)

Details: `CONVERGENCE_ANALYSIS.md` §1, `convergence_600k/`.

* **Coverage.** The windows cover the full stage-2 history at 1,000-iteration resolution, so
  the final 100k iterations are spanned by the windows ending at 550k and 600k.
* **Parameters were still drifting at 600k.** The maximum relative change over 550k → 600k was
  7.1% (A, $t_p$), 9.5% (B, $t_p$), 5.8% (C, $R_m$) and 12.5% (D, $t_i$). Between 6 and 12 parameters
  moved by more than 1%. $t_p$ was at its upper bound in C and D.
* **The losses carried almost no convergence signal.** Fitted 50k trends were $`-11\%`$ to $`-41\%`$, but
  none was distinguishable from zero because the jitter is a factor of about 3.
* **Gradient norms were not usable.** They are dominated by the Adam oscillation of the network
  at the constant learning rate (factors of 1.7 to 15 between checkpoints 5k apart).
* **Convergence and accuracy are separate questions.** Run A started at the truth and was not
  converged either.
* **Criterion fixed in advance** (21:08, before the extension code existed):
  * PC: maximum relative parameter change over 50k iterations $`\le 1\%`$;
  * OC and GC: the 95% CI of the total-loss and glucose-loss trends contains 0;
  * converged ⇔ PC ∧ OC ∧ GC.

## 5. Controlled extension of run B

Details: `CONVERGENCE_ANALYSIS.md` §3 to §5, `extension_eval/`, figure
`fig1_parameter_trajectories_extension`.

* **Mechanism.** The verified checkpoint resume was used through `extend_from`. Before use it was
  validated as bitwise identical to an uninterrupted run (`recovery_report_m4.json`).
* **Block 1, 600k → 700k.** PC fell from 9.53% to 2.56%, and the number of parameters drifting
  more than 1% fell from 12 to 7. That met the progress rule (ratio 0.27 $\le 0.70$), so block 2 was
  authorised.
* **Block 2, 700k → 800k.** PC fell to 0.87%, with 0 parameters drifting more than 1%. **The
  criterion was met.** The approved maximum of 800k was not exceeded.

| | 600k | 700k | 800k |
|---|---|---|---|
| Median parameter error | 4.4% | 1.6% | 0.7% |
| Parameters within 3% | 5 / 17 | 12 / 17 | 16 / 17 |
| $t_p$ | +11.9% | +3.4% | +1.6% |
| $C_2$ | $`-75.9\%`$ | $`-75.9\%`$ | $`-75.9\%`$ |
| Latent states, max unseen rel. $L^2$ | $3.7\times 10^{-2}$ | $1.4\times 10^{-2}$ | $7.8\times 10^{-3}$ |
| Glucose RMSE at observations [mg] | 0.70 | 1.02 | 0.65 |
| ODE residual, max normalised RMS | $4.6\times 10^{-3}$ | $3.2\times 10^{-3}$ | $3.1\times 10^{-3}$ |
| Forecast, G rel. $L^2$ after the meal | $4.9\times 10^{-3}$ | $1.8\times 10^{-3}$ | $7.8\times 10^{-4}$ |

The extension improved parameter recovery (except $C_2$), state reconstruction, ODE residuals and
forecasting. It did not improve the glucose fit, which was already at the network's oscillation
level.

## 6. Local parameter sensitivity

Details: `PARAMETER_SENSITIVITY.md`, `sensitivity/`. Figures: `fig3`, `fig4`, `fig5`.

* **Method.** Complex-step derivatives through the DOP853 solution, in log-parameter
  coordinates, scaled by the RMS of G. They were validated against central differences
  (relative difference $\le 9.7\times 10^{-7}$). The rank tolerance is $10^{-6}$ $\sigma_1$, set by that derivative accuracy.
* **At the truth, glucose only.** The matrix has full numerical rank 17 with condition number
  $2.5\times 10^{4}$ (rank 15 at a tolerance of $10^{-3}$).
  * The weakest direction is essentially the $C_2$ axis (component 1.00).
  * The second weakest is an insulin-uptake combination of $C_4$, $U_0$, $C_5$, $R_m$ and ti.
  * $C_2$'s sensitivity norm ($1.7\times 10^{-3}$) is 39 times below the next parameter (E, 0.066). $t_p$ (0.257)
    is among the more sensitive parameters.
* **At B's estimates.** Condition number $3.0\times 10^{11}$ and rank 16, because $C_2 \approx 35$ sits in the
  saturated regime ($C_2$ column norm $3.0\times 10^{-11}$).
* **Strongest correlations.** $C_2$–$`U_b`$ +0.93, $t_p$–$`t_d`$ $-0.92$, $C_1$–$`C_4`$ $-0.92$, $C_4$–$`C_5`$ +0.90. These match
  the directions along which the Milestone 3 runs drifted together.

## 7. $C_2$

Details: `PARAMETER_SENSITIVITY.md` §5, `c2/`, `fig6_c2_perturbation`.

$f_2 = U_b(1-e^{-u})$ with $u=G/(C_2 V_g)$.

* **At $C_2 = 144$ (truth).** u ranges from 5.75 to 13.0 on the true trajectory, and $f_2$ is at least
  0.99683 Ub.
* **At $C_2 = 35$ (inferred).** u ranges from 23.7 to 53.6, and $f_2=U_b$ to $5\times 10^{-11}$.
* **The saturation bounds the effect.** Lowering $C_2$ can only remove a deficit of at most
  0.23 mg/min, which is 0.027% of G. Below $C_2 \approx 70$ that deficit is already gone.
* **Perturbation with all other parameters at truth.** Changing $C_2$ alone moves G by $2.7\times 10^{-4}$
  (relative $L^2$) for any $C_2$ between 28.8 and 72, and by up to $4.1\times 10^{-3}$ at the upper bound. The
  five unobserved states behave the same way: their sensitivity to ln $C_2$ falls from about $3\times 10^{-3}$
  at the truth to about $6\times 10^{-11}$ at $C_2 = 35$.
* **Compensation is minor.** Re-fitting the other 16 parameters reduces the glucose misfit on
  the plateau to 0.16 mg, mostly through $U_b$ ($`-0.7\%`$) with small $t_p$ and $t_i$ adjustments
  (`PROFILE_ANALYSIS.md` §2).
* **Why it does not recover.** At $C_2 \approx 35$ the local gradient is zero to $10^{-10}$, so once the
  optimiser has moved below about 70 nothing pulls it back.
* **Consistency with the paper.** The paper's own Test 1 and Test 2 estimates of $C_2$ are also
  strongly low: 52.6 ($`-63.5\%`$) and 44.9 ($`-68.8\%`$).

## 8. Profile analysis

Details: `PROFILE_ANALYSIS.md`, figures `fig7_profile_C2` and `fig8_profile_tp`.

* **C2.** The only minimum is at the truth ($6.2\times 10^{-5}$ mg). The profile is flat at 0.164 mg from the
  lower bound to 72, and rises to 1.17 mg at the upper bound. The same shape holds with $x(1799)$
  imposed.
* **tp.** A sharp single minimum at the truth: 1.6 to 2.5 mg at $\pm 0.5$, and 9 to 12 mg at the
  bounds. Imposing $x(1799)$ steepens the profile 1.7 to 2.8 times. In the glucose-only
  configuration, $C_2$ and $t_i$ hit bounds as compensators.
* **Starting points.** The two starts (truth and SBINN) agree in every glucose-only fit, so no
  multiple minima appear on these grids.
* **Fit completion.** 27 of 34 terminal-state fits stopped at the 60-evaluation cap, so those
  values are upper bounds.
* **No confidence intervals.** No noise model is defined, so none are reported.

## 9. Observation configurations

Details: `PARAMETER_SENSITIVITY.md` §6, `fig9_observation_configurations`.

* **Initial state.** $x(0)$ has identically zero parameter sensitivity, so it is not counted as
  information about θ.
* **Terminal state imposed exactly** (as by the SBINN's hard constraint). It fixes 6 independent
  parameter combinations, leaving an 11-dimensional space for glucose. The conditioning of that
  space at the truth improves from $2.5\times 10^{4}$ to $1.8\times 10^{3}$.
* **Terminal state as 6 soft rows** among 368. Almost no effect (condition number $2.3\times 10^{4}$).
* **C2.** Unchanged in every configuration (same column norm). At $C_2 \approx 35$ the hard-constraint
  conditioning is still $2.9\times 10^{10}$.
* **tp.** Its correlations with $t_i$ and E strengthen ($-0.95$ and +0.93), and its profile steepens.
* **Second weak direction.** It shifts towards ($C_4$, $U_m$, $U_0$, $\beta$, $R_m$).
* The inverse problem is not glucose-only: $x(0)$ and $x(1799)$ are known in full.

## 10. Optimisation versus identifiability

| Finding | Classification | Evidence | Uncertainty |
|---|---|---|---|
| Errors of the 16 parameters other than $C_2$ in run B at 600k (largest $t_p$ +11.9%, $t_i$ $`-4.7\%`$, E +5.5%) | **Supported optimisation limitation** | drift 9.5% per 50k at 600k; convergence by the pre-registered criterion at 800k with all 16 within 2.8%; $t_p$ profile has one sharp minimum at the truth; B's 600k parameters re-simulated with the ODE misfit glucose by 11.0 mg, versus 2.5 mg for the best ODE fit at $t_p = 6.5$ (the network fit hid the inconsistency in the ODE residual) | one run, one seed; noise-free data |
| $C_2$ underestimated by about 76% in every run | **Supported practical identifiability limitation** (from below, for these meals, glucose range, $x(0)$, $x(1799)$ and noise-free observations) | saturation of $f_2$; sensitivity 39× below the next parameter; weakest singular direction; flat profile for $C_2 \le 72$ at 0.16 mg, below the SBINN's 0.65 to 1.0 mg fit fluctuation; terminal state does not help; converged (< 0.1% per 50k) to a wrong value; the paper's $C_2$ is also low | the flat region is exponentially small, not exactly zero, so an exact optimiser could in principle recover $C_2$ from noise-free data; any realistic noise would hide it |
| Structural non-identifiability of any Test 1 parameter | **Not supported** (classified as possible only in the sense that it was not formally tested) | full numerical rank 17 at the truth; unique profile minima at the truth for $C_2$ and $t_p$ | local analysis and two profiles only; no global or differential-algebra test |
| Insulin-uptake combination ($C_4$, $U_0$, $C_5$, $R_m$, $t_i$; $U_m$, $\beta$ with $`x(1799)`$) | **Inconclusive** | second weak direction ($\sigma/\sigma_1=4.1\times10^{-4}$); $C_4$ was the last parameter to settle; nevertheless recovered within 2.8% at 800k without noise | may become a practical limitation with noisy data; not tested |
| Runs A, C, D (and Test 2) at 600k, including $t_p$ at the upper bound in C and D | **Inconclusive** | not converged; not extended (as authorised) | consistent with B's optimisation picture but not demonstrated |

## 11. Tests, validation and resources

* **Tests.** 40 passed (33 at the end of Milestone 3), covering checkpoint extension and
  complex-step sensitivities.
* **Bitwise validations.**
  * Extension versus an uninterrupted run.
  * The trainer versus the `cb047fc` trainer.
  * Environment equivalence (§3).
  * Source checkpoints re-hashed after both blocks and again on 2026-11-21.
* **Derivative validation.** Complex-step versus finite differences agree to $\le 9.7\times 10^{-7}$ relative.
* **Compute, CPU only** (no GPU, no Kaggle):
  * Extension block 1: 654 s. Block 2: 2,084 s, slowed by another session's load. Both ran as a
    single process with 4 threads at nice 10.
  * Profile analysis: 5,970 s wall on 3 worker processes.
  * Environment checks: about 3 min. Figures: 5 s. Test suite: about 10 s.
  * Sensitivity computation time was not recorded; it is minutes, not hours.
* **Disk.**
  * New run directories: 5.7 MB. Identifiability results: 8.7 MB.
  * New virtual environment: 836 MB. The old one (842 MB) is kept.
  * 61 GiB free on 2026-11-21.
* **Figures.** `results/validation/identifiability/figures/`, `fig1` to `fig9` in PNG and PDF:
  * parameter trajectories and drift windows;
  * singular value spectrum and sensitivity heatmap;
  * weak directions and $C_2$ perturbation;
  * $C_2$ and $t_p$ profiles;
  * observation configurations.

  Extension evaluation figures are in `extension_eval/figures/`. Milestone 1 to 3 figures are
  unchanged.

## 12. Remaining uncertainties and recommendation

Remaining uncertainties:

1. Convergence was shown for one run and one seed. A, C, D and Test 2 remain at 600k and
   unconverged.
2. Everything is noise-free and synthetic. The practical identifiability of $C_2$ and of the
   insulin-uptake combination under realistic noise is untested.
3. The analysis is local (linearised) plus two coarse profiles. Configuration B profile values
   are upper bounds because of the evaluation cap.
4. The meaning of "converged" depends on the 1% per 50k threshold. At the constant learning rate,
   the network itself never stops oscillating.

**Recommendation: CONDITIONAL GO for Milestone 5.** Conditions:

* **(a)** The locked 600k results are presented as the protocol result and labelled
  unconverged. The 800k result is presented as a controlled extension of one run.
* **(b)** $C_2$ is presented as a practical identifiability limitation under this design, with the
  synthetic, noise-free caveat, not as a structural result.
* **(c)** The 800k convergence is not generalised to A, C, D or Test 2.
* **(d)** The $x(0)$ and $x(1799)$ information is stated whenever recovery is discussed.

Commit of the Milestone 1 to 4 work awaits approval.
