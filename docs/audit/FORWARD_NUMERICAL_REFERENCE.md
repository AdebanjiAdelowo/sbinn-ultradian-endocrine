# Forward problem: numerical reference solution

Date: 2026-11-16. Produced by `scripts/validate_forward.py` (CPU, about 15 to 40 s) using
`src/sbinn_ultradian/evaluation.py::solve_reference`. Raw numbers:
`results/validation/forward/solver_comparison.csv` and `validation_summary.json`. Figure:
`results/validation/forward/figures/fig5_solver_convergence.{png,pdf}`.

## Set-up

* Equations: Eq. (S6) and (S7) of S4 Text, implemented in `model.py::rhs` (unchanged). Nominal
  parameters, x(0) = [36 mU, 44 mU, 11000 mg, 0, 0, 0], meals (300, 60 g), (650, 40 g),
  (1100, 50 g), k = 1/120 per min.
* Domain: [0, 1799] min, which is the SBINN training window (collocation times 0, 1, ..., 1799).
* Evaluation set: 19,991 times (dense grid dt = 0.1 min plus 2,000 uniform random times,
  seed 0). States are read from each solver's dense output.
* Tolerances: relative rtol and absolute atol = rtol × [100, 100, 10^4, 100, 100, 100] (mU,
  mU, mg, mU, mU, mU), i.e. scaled to each state's magnitude.
* Meal handling: IG(t) jumps by m_j k at t_j (500, 333.3 and 416.7 mg/min), so dG/dt is
  discontinuous while the states stay continuous. "Restart at meals" integrates
  [0, 300), [300, 650), [650, 1100), [1100, 1799] separately, carrying the state across, so no
  step crosses a jump. "No restart" leaves the jump to step-size control. At t = t_j itself
  the code uses H(0) = 1/2 (matching the reference code); this value affects only the
  residual at the three collocation points t = 300, 650, 1100, never the integrated solution.

## Reference choice

**Reference = DOP853, rtol = 1e-13, restart at meals** (24,338 RHS evaluations, 1,458 steps).
Cross-check: Radau IIA (implicit, different family), rtol = 1e-13, restart at meals
(208,978 evaluations). Maximum relative difference per state (max over t of |difference|,
divided by max |x|):

| Ip | Ii | G | h1 | h2 | h3 |
|---|---|---|---|---|---|
| 4.6e-12 | 3.5e-12 | 2.2e-12 | 4.8e-12 | 3.2e-12 | 2.7e-12 |

The reference is therefore accurate to about 5e-12 relative. The SBINN errors reported in
MILESTONE_2_FORWARD_VALIDATION.md are at or above 3.6e-5 relative, more than six orders of
magnitude larger, so reference error does not affect any SBINN metric.

Previously used generator: `model.py::simulate` (LSODA, rtol 1e-10, atol 1e-8, restart at meals)
agrees with the authors' `data_generation.py` (`odeint`, default tolerances) to ≤ 1.0e-7
relative (Milestone 1).

## Tolerance refinement (selected rows; all 36 rows in the CSV)

Error = max over states of the maximum relative error against the reference.


| Method | rtol | restart at meals | nfev | max rel err (all states) |
|---|---|---|---|---|
| DOP853 | 1e-04 | True | 2075 | 5.42e-03 |
| DOP853 | 1e-04 | False | 2135 | 5.81e-03 |
| DOP853 | 1e-08 | True | 7103 | 2.16e-06 |
| DOP853 | 1e-08 | False | 6434 | 3.12e-06 |
| DOP853 | 1e-12 | True | 18833 | 3.58e-11 |
| DOP853 | 1e-12 | False | 17249 | 1.02e-10 |
| Radau | 1e-04 | True | 2085 | 6.52e-04 |
| Radau | 1e-04 | False | 1957 | 3.22e-04 |
| Radau | 1e-08 | True | 14953 | 6.91e-08 |
| Radau | 1e-08 | False | 13940 | 2.55e-08 |
| Radau | 1e-12 | True | 118305 | 9.56e-12 |
| Radau | 1e-12 | False | 117215 | 5.63e-12 |
| LSODA | 1e-04 | True | 1531 | 1.12e-03 |
| LSODA | 1e-04 | False | 1366 | 9.60e-04 |
| LSODA | 1e-08 | True | 3049 | 1.56e-07 |
| LSODA | 1e-08 | False | 3101 | 1.15e-07 |
| LSODA | 1e-12 | True | 6371 | 1.55e-11 |
| LSODA | 1e-12 | False | 7013 | 4.03e-11 |


Findings:

1. All three methods converge monotonically as rtol decreases (fig5, left); the error tracks
   rtol to within one to two orders of magnitude. DOP853 is the least accurate per tolerance
   at loose rtol (error 3.5e-2 at rtol 1e-3) and the most efficient explicit method at tight
   rtol. LSODA reaches 1.5e-11 with only 6,371 evaluations.
2. At rtol 1e-12, DOP853, Radau and LSODA agree with the reference to ≤ 1.0e-10 with or without
   restarts.
3. **Restarting at meals has no consistent effect at these tolerances.** It helps DOP853 at
   rtol 1e-12 (3.6e-11 vs 1.0e-10) and LSODA at rtol 1e-12 (1.5e-11 vs 4.0e-11), but Radau without
   restarts is slightly more accurate (e.g. 5.6e-12 vs 9.6e-12). Because the jump is in the
   derivative, not the state, adaptive step control resolves it by rejecting steps. The reference
   keeps restarts because they remove the dependence on step rejection at no cost.
4. Every run reported `success`; no step-size failures, no negative values (the minimum state
   value 0 is h1 = h2 = h3 = 0 at t = 0, by the initial condition).
5. Initial condition: x(0) is returned exactly by DOP853 and Radau (error 0); LSODA differs by at
   most 1.8e-12 mg (dense-output round-off).

## Physiological consistency of the reference (t in [0, 1799] min)

| Check | Value | Comment |
|---|---|---|
| Glucose concentration G / Vg | 82.8 to 187.6 mg/dl | normal fasting to post-prandial range |
| Plasma insulin Ip / Vp | 11.1 to 123.5 µU/ml | |
| Interstitial insulin Ii / Vi | 4.0 to 42.2 µU/ml | minimum is the initial value |
| Delay states h1 to h3 | ≥ 0 everywhere | start at 0 by x(0) |
| Glucose peak spacing (prominence ≥ 50 mg) | 85 to 178 min (12 intervals) | ultradian range of Sturis et al. (roughly 80 to 180 min) |
| Glucose delivered by meals in [0, 1799] | numerical 149,849.36 mg vs analytic Σ m_j (1 − e^{−k(1799 − t_j)}) = 149,849.36 mg | difference 8e-3 mg (trapezoid rule on dt = 0.1) |
| x(1799) | Ip 49.61, Ii 118.19, G 10638.45, h1 49.77, h2 49.93, h3 50.07 | matches the reference code's data to 1e-7 relative |

The peak-spacing range is a plausibility check, not a validation against data; the Sturis
range is quoted from the model's literature, not re-derived here.

## Tests covering the reference

`tests/test_forward_validation.py`: DOP853, Radau and `simulate` agree to 1e-8 on [0, 700]; the
error decreases monotonically for rtol 1e-4, 1e-6, 1e-8; x(0) exact; continuity of G and the
m_j k jump of dG/dt at t = 300; positivity and glucose range; finite-difference derivative of the
reference matches f(x, t) to 1e-4 relative away from meals.
