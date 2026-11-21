# Profile analysis for $C_2$ and $t_p$

Date: computation 2026-11-18 (finished 15:24 CET), report written 2026-11-21. Tool:
`scripts/profile_analysis.py`. Output: `results/validation/identifiability/profiles/`
(`profiles.json`, `profiles.csv`, `profile_quick.json` = an earlier 700k-start trial, not used
below), log `results/validation/identifiability/profile_run.log`. Figures:
`results/validation/identifiability/figures/fig7_profile_C2.{png,pdf}`, `fig8_profile_tp.{png,pdf}`.

**The data are synthetic and noise-free.** No observation-noise model is defined, so the profile
objectives below are reported as glucose misfits in mg and **no confidence intervals are
derived from them.**

## 1. Method

* Model: Eq. (S6) solved with the validated DOP853 reference solver (restart at meals), the 17
  Test 1 parameters, $V_p$, $V_i$, $V_g$, $C_3$ fixed, the same $x(0)$ and training meals as the inverse
  experiments.
* Observations: the 362 glucose samples of the inverse experiments ($G_{\mathrm{ref}}$ = RMS of G on
  [0, 1799] = 11,240 mg).
* For each fixed value of the profiled parameter the other 16 parameters are re-fitted by
  bounded nonlinear least squares (`scipy.optimize.least_squares`, `trf`, `x_scale="jac"`,
  ftol = xtol = gtol = $10^{-12}$, max_nfev = 60) in **log coordinates** within the locked search
  bounds, with a complex-step Jacobian; solver rtol $10^{-9}$.
* Two observation configurations (as in `PARAMETER_SENSITIVITY.md` §6):
  * **A**: residuals $[G(t_i)-G_i^{\mathrm{obs}}]/G_{\mathrm{ref}}$.
  * **B**: A plus the 6 terminal rows $1000[x_s(1799)-x_s^\ast(1799)]/x_{\mathrm{ref},s}$, i.e. the full
    state at $t = 1799$ imposed approximately, as the SBINN's hard output constraint does. $x(0)$ is
    fixed in both and is not counted as a measurement of $\boldsymbol{\theta}$.
* Two starts per grid point: the truth, and the SBINN estimate of run B at 800k
  (`runs/m4B_ext800k/checkpoints/ckpt_final.pt`).
* Reported objective: glucose RMSE [mg] at the 362 observation times after the re-fit; the
  profile value is the better of the two starts.
* Grids (documented in `profiles.json`): $C_2\in\lbrace28.8,35,50,72,100,144,200,259.2\rbrace$ (bounds $28.8$ and $259.2$, truth $144$), and $t_p\in\lbrace4.0,4.5,\ldots,8.0\rbrace$ (bounds $4.0$ and $8.0$, truth $6.0$).
* 68 fits, 3 worker processes, wall time 5,970 s.

Global optimum: the truth itself gives a glucose RMSE of $2.0\times 10^{-6}$ mg (re-simulation). At the true
grid points the re-fits stop at $6.2\times 10^{-5}$ mg (A) and $1.8\times 10^{-4}$ to $2.3\times 10^{-4}$ mg (B), limited by the fit
tolerances, not by the data.

### Fit completion (read before using the B numbers)
All 34 configuration A fits terminated on a tolerance criterion. In configuration B, **27 of 34
fits stopped at the evaluation cap of 60** (all 17 SBINN starts, 10 of 17 truth starts). B values
are therefore **upper bounds** on the profile. Where the two B starts differ (for example
$C_2 = 144$: $2.3\times 10^{-4}$ mg from the truth versus 0.27 mg from the SBINN start), the difference is this
cap, not evidence of a second minimum. A larger cap was not run (lightweight scope).

## 2. $C_2$ profile

| $C_2$ | 28.8 | 35 | 50 | 72 | 100 | **144** | 200 | 259.2 |
|---|---|---|---|---|---|---|---|---|
| A: glucose RMSE [mg] | 0.164 | 0.164 | 0.164 | 0.163 | 0.148 | **$6.2\times 10^{-5}$** | 0.476 | 1.17 |
| B: glucose RMSE [mg] (upper bound) | 0.219 | 0.219 | 0.219 | 0.218 | 0.199 | **$2.3\times 10^{-4}$** | 0.687 | 2.56 |
| A: $x(1799)$ max relative mismatch | $1.6\times 10^{-3}$ | $1.6\times 10^{-3}$ | $1.6\times 10^{-3}$ | $1.6\times 10^{-3}$ | $1.5\times 10^{-3}$ | $9.7\times 10^{-8}$ | $6.1\times 10^{-3}$ | $1.6\times 10^{-2}$ |

Re-fitted partners in A (truth start): for every $C_2 \le 72$ the other parameters are the same to
four digits: $U_b$ 71.50 ($`-0.7\%`$), $t_p$ 6.033 (+0.55%), $t_i$ 99.6 ($`-0.4\%`$), $t_d$ 11.99, E 0.200. Above the
truth the compensation is larger: at $C_2 = 259.2$, $U_b$ 79.07 (+9.8%), $t_p$ 5.68 ($`-5.3\%`$), $t_i$ 103.8.

Findings:

1. **Single minimum at the truth, flat region below it.** For $C_2 \le 72$ the profile is flat to
   three digits (0.164 mg, $1.5\times 10^{-5}$ of $G_{\mathrm{ref}}$), in both configurations. This is the saturation
   shown in `PARAMETER_SENSITIVITY.md` §5: once u = $G/(C_2 V_g)$ > ~10 on the whole trajectory,
   $f_2\approx U_b$, and every smaller $C_2$ produces the same glucose curve.
2. **Asymmetry.** Raising $C_2$ to its upper bound costs 7 times more (1.17 mg) than lowering it to
   its lower bound (0.164 mg): the data constrain $C_2$ from above, not from below.
3. **Compensation is small and specific.** $U_b$ absorbs the residual deficit of $f_2$ ($`-0.7\%`$), with
   small $t_p$ and $t_i$ adjustments. $U_b$ is $C_2$'s strongest correlation partner (+0.93, sensitivity
   analysis §4).
4. **Terminal state does not resolve C2.** Configuration B has the same flat region; the
   terminal mismatch of the glucose-only fits on the plateau is only $1.6\times 10^{-3}$.
5. **Scale relative to the SBINN.** The plateau penalty (0.16 to 0.22 mg) is 3 to 6 times smaller
   than the SBINN's own glucose misfit at the observations, which fluctuates between 0.65 and
   1.0 mg between checkpoints (`CONVERGENCE_ANALYSIS.md` §4). The network cannot resolve a
   difference of this size, which is consistent with $C_2$ staying at 34.65 throughout the
   extension.
6. **Boundary effects:** none of the free parameters reached a bound in the $C_2$ profile.

## 3. $t_p$ profile

| $t_p$ | 4.0 | 4.5 | 5.0 | 5.5 | **6.0** | 6.5 | 7.0 | 7.5 | 8.0 |
|---|---|---|---|---|---|---|---|---|---|
| A: glucose RMSE [mg] | 11.7 | 7.75 | 4.36 | 1.57 | **$6.2\times 10^{-5}$** | 2.47 | 4.88 | 7.08 | 9.09 |
| B: glucose RMSE [mg] (upper bound) | 25.7 | 16.9 | 9.83 | 4.35 | **$1.8\times 10^{-4}$** | 4.18 | 8.39 | 12.8 | 17.1 |
| A: $x(1799)$ max relative mismatch | 0.19 | 0.16 | 0.099 | 0.039 | $1.0\times 10^{-7}$ | 0.060 | 0.13 | 0.20 | 0.27 |
| A: free parameters at a bound | $t_i$, $C_2$ | $C_2$ | $C_2$ | $C_2$ | none | $C_2$ | $C_2$ | $C_2$ | $C_2$ |

Findings:

1. **Sharp, single minimum at the truth** in both configurations. Both starts reach the same
   value in A at every grid point (agreement to four digits), so there is no sign of multiple
   minima on this grid. The grid spacing is 0.5, so the shape between 5.5 and 6.5 is not
   resolved; the V shape in the figure is an interpolation.
2. **The terminal state sharpens the $t_p$ profile.** Glucose-only compensations at $t_p\ne 6$ violate
   $x(1799)$ by 4% to 27%. When B forbids them, the glucose misfit grows by a factor of 1.7 to 2.8.
   This is consistent with the stronger $t_p$–$`t_i`$ and $t_p$–E correlations under B in the sensitivity
   analysis.
3. **Boundary effects in A.** The best glucose-only compensation for a wrong $t_p$ drives $C_2$ to a
   search bound (upper for $t_p < 6$, lower for $t_p > 6$), and $t_i$ to its upper bound 140 at $t_p = 4$.
   The A profile away from the truth is therefore bound-limited and would be lower with wider
   bounds. In B, the reported (better-start) fits keep $C_2$ interior (35 to 220); one capped
   SBINN-start fit ($t_p = 4.5$) ends at the lower $C_2$ bound.
4. **Comparison with the SBINN at 600k.** Run B had $t_p = 6.71$ at 600k with a network glucose
   misfit of 0.70 mg. The best ODE fit with $t_p$ fixed at only 6.5 already costs 2.5 mg (A) to
   4.2 mg (B). Re-simulating B's 600k parameters with the ODE gives 11.0 mg (700k: 3.3 mg,
   800k: 1.7 mg). The 600k $t_p$ was not an alternative explanation of the data. The network matched
   the glucose observations while the ODE residual absorbed the inconsistency, and continued
   training removed it ($t_p$ 6.09 at 800k).

## 4. Summary

| Parameter | Profile shape | Flat region | Multiple minima | Boundary effects | Effect of $x(1799)$ |
|---|---|---|---|---|---|
| $C_2$ | minimum at truth; flat below ~72; rises above | $C_2\in[28.8,72]$ (lower bound reached) | none on the grid | plateau extends to the lower bound | none on $C_2$ |
| $t_p$ | sharp minimum at truth | none | none on the grid | A: $C_2$ and $t_i$ hit bounds as compensators | steepens the profile 1.7 to 2.8 times |

## 5. Limitations

* Synthetic, noise-free data; no noise model, so no confidence intervals or likelihood-ratio
  thresholds.
* Coarse grids (8 and 9 points); minima between grid points are not resolved.
* 27 of 34 configuration B fits hit the 60-evaluation cap: B values are upper bounds.
* Bounded fits within the locked search ranges; profiles touching a bound are bound-limited.
* Profiles are computed with the exact ODE solver, not with the SBINN. They describe what the
  data can determine, not what the network training reaches.
