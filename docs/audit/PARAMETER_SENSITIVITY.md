# Local parameter sensitivity

Date: 2026-11-18. Tools: `src/sbinn_ultradian/sensitivity.py`, `scripts/sensitivity_analysis.py`,
`scripts/c2_investigation.py`. Output: `results/validation/identifiability/sensitivity/`
(`sensitivity_report.json`, `singular_values.csv`, `sensitivity_norms.csv`, `fd_validation.csv`,
`S_A_*.npy`, `S_B_*.npy`) and `results/validation/identifiability/c2/`. Synthetic, noise-free data.

**A local sensitivity analysis describes the linearised map from parameters to observations at
one parameter vector. A small singular value means weak local information, not structural
non-identifiability, which is a global property of the model and observation map.**

## 1. Method

* Model: Eq. (S6), the 17 Test 1 parameters; Vp, Vi, Vg, C3 fixed; x(0) and the three training
  meals as in the experiments.
* Coordinates: φ_j = ln θ_j (all parameters are positive), so every column is a response to a
  relative parameter change and units cancel.
* Derivatives: **complex step** through the entire DOP853 solution (rtol 1e-11, restart at
  meals): ln θ_j → ln θ_j + i·1e-20, S = Im(x)/1e-20. The right-hand side is analytic in states and
  parameters (the Heaviside factor depends on real time only). **Validated** against central
  differences (rtol 1e-12) for C2, tp, E, k, Ub, β, ti at the truth: maximum relative difference in
  G 3.2e-8 to 9.7e-7 with step 1e-4 in ln θ (`fd_validation.csv`; 3 FD steps tested); unit tests in
  `tests/test_sensitivity.py`.
* Matrix: S_ij = ∂G(t_i)/∂ln θ_j / G_ref over the 362 glucose observation times
  (G_ref = RMS of G on [0, 1799] = 11,240 mg), divided by √362. A singular value σ is therefore the
  RMS relative change of the glucose observations per unit (e-fold) change of the parameters along
  its singular direction.
* Numerical rank tolerance: σ_k > 1e-6 σ_1, set by the verified derivative accuracy (≤ 1e-6
  relative); "practical" counts at 1e-3 and 1e-2 are also reported.
* Points: the truth (primary) and run B's parameter vectors at 600k, 700k and 800k.

## 2. Parameter-wise sensitivity (truth, glucose only)

Column norms (RMS relative change of G per e-fold change of the parameter):

a1 1.53, C1 0.957, Rg 0.363, td 0.321, β 0.261, **tp 0.257**, Rm 0.256, C5 0.206, C4 0.201,
Um 0.164, Ub 0.143, k 0.134, ti 0.105, U0 0.0768, α 0.0668, E 0.0658, **C2 0.00169**.

C2 is 39 times less sensitive than the next parameter (E); tp is among the more sensitive
parameters. At B's estimates C2's column norm is 3.0e-11 (C2 ≈ 35, see §5).

Time variation (`fig4_sensitivity_heatmap`): k has zero sensitivity before the first meal and
peaks at t = 320 min (just after it); a1 dominates the first 300 min (peak at t = 92); tp is
sensitive throughout (RMS 0.24 before, 0.28 after the first meal); C2's sensitivity is largest in
the glucose troughs (peak 4.7e-3 at t = 1344), where G/(C2 Vg) is smallest.

## 3. Singular values and weak directions

| Point | Config | σ_k/σ_1 (smallest three) | Condition number | Rank (1e-6) | Rank (1e-3) |
|---|---|---|---|---|---|
| truth | A: glucose only | 1.0e-3, 4.1e-4, 4.0e-5 | 2.5e4 | 17 | 15 |
| B 600k | A | 9.5e-4, 4.1e-4, 3.3e-12 | 3.0e11 | 16 | 14 |
| B 700k | A | 1.0e-3, 4.1e-4, 3.3e-12 | 3.0e11 | 16 | 15 |
| B 800k | A | 1.0e-3, 4.1e-4, 3.3e-12 | 3.0e11 | 16 | 15 |

Weakest right singular vectors (largest components):

| Point | Weakest | Second weakest |
|---|---|---|
| truth | C2 +1.00 (U0 −0.06, Ub +0.04) | C4 −0.54, U0 −0.50, C5 −0.48, Rm −0.27, ti +0.25 |
| B 800k | C2 +1.00 (others ≤ 0.005) | C4 −0.55, U0 −0.49, C5 −0.48, Rm −0.26, ti +0.25 |

The weakest direction is essentially the C2 axis; the second is an insulin-uptake combination
(C4, U0, C5 in f3 and the κ term, with Rm and ti), consistent with these being the slowest
parameters to settle in training (C4 was the last parameter to fall below 1% drift).

## 4. Pairwise correlations (truth, from the pseudo-inverse of the Fisher information SᵀS)

Strongest, glucose only: C2–Ub +0.93, tp–td −0.92, C1–C4 −0.92, C4–C5 +0.90, C1–α +0.89,
C4–α −0.86, a1–C5 +0.86, tp–Ub −0.85. tp's strongest partners: td −0.92, Ub −0.85, ti −0.84.
With the terminal state added: C2–Ub +0.95, tp–ti −0.95, C4–Um +0.95, tp–td −0.93, C4–β −0.93,
E–tp +0.93. These pairs are the directions along which the inverse runs drifted together
(E up, tp to its bound, ti down in Milestone 3).

## 5. C2

f2(G) = Ub (1 − e^{−u}), u = G/(C2 Vg); ∂f2/∂ln C2 = −Ub u e^{−u}.

| Quantity on the true trajectory, t ∈ [0, 1799] | C2 = 144 (truth) | C2 = 35 (inferred) |
|---|---|---|
| u = G/(C2 Vg) | 5.75 to 13.0 | 23.7 to 53.6 |
| min f2 / Ub | 0.99683 | 1 − 5e-11 |
| max \|∂f2/∂ln C2\| [mg/min] | 1.31 | 8.9e-8 |
| max deficit Ub e^{−u} [mg/min] | 0.228 | 3.8e-9 |
| RMS relative sensitivity of G to ln C2 | 1.7e-3 | 3.9e-11 |
| same for Ip, Ii, h1, h2, h3 | 3.4e-3, 2.3e-3, 3.1e-3, 2.9e-3, 2.6e-3 | 4.6e-11 to 7.3e-11 |

C2 perturbations with every other parameter, x(0) and the meals true (`c2_perturbation.csv`,
`fig6_c2_perturbation`): relative L2 change of G on [0, 1799] versus C2 = 144 is

| C2 | 28.8 | 35 | 50 | 72 | 100 | 200 | 259.2 |
|---|---|---|---|---|---|---|---|
| G rel L2 | 2.68e-4 | 2.68e-4 | 2.68e-4 | 2.67e-4 | 2.51e-4 | 1.28e-3 | 4.05e-3 |

Mathematically: at the true glucose levels f2 is already within 0.32% of its plateau Ub, so
lowering C2 can only remove a deficit of at most 0.23 mg/min (a 0.027% relative change of G),
and below C2 ≈ 70 that deficit is already gone; all such values produce the same trajectory.
Raising C2 above the truth moves u toward the knee of the exponential and changes G more. The
data therefore constrain C2 from above more than from below, and at C2 ≈ 35 the local gradient
is zero to 1e-10: an optimiser that has moved C2 below about 70 receives no signal to move it
back. Compensation by other parameters is quantified in PROFILE_ANALYSIS.md.

## 6. Observation configurations

Config A: glucose at the 362 observation times. Config B: A plus the full state at t = 1799 (the
SBINN's terminal constraint). The full state at t = 0 contributes nothing: its sensitivity rows
are identically zero (maximum |∂x(0)/∂θ| = 0), so it is not counted as information about θ.

| Point | A: cond | B soft (6 rows, equal weight): cond | B hard: rank of terminal rows | B hard: dim of remaining space | B hard: cond of glucose in that space |
|---|---|---|---|---|---|
| truth | 2.5e4 | 2.3e4 | 6 | 11 | 1.8e3 |
| B 800k | 3.0e11 | 2.7e11 | 6 | 11 | 2.9e10 |

* Imposing x(1799) exactly fixes 6 independent parameter combinations (singular values of the
  terminal rows relative to the first: 1, 0.53, 0.10, 0.023, 0.0042, 1e-4), leaving an
  11-dimensional space for the glucose data, where the conditioning improves from 2.5e4 to 1.8e3
  at the truth.
* As 6 equally weighted rows among 368 the terminal state changes almost nothing (cond 2.5e4 →
  2.3e4; C2 and tp column norms change by 0.6%). Its value comes from being exact, which is what
  the SBINN's hard constraint does.
* The weakest direction remains the C2 axis in every configuration; the terminal state does not
  resolve C2 (its column norm is unchanged, and at C2 ≈ 35 the hard-constraint conditioning is still
  2.9e10).
* The second weak direction changes from (C4, U0, C5) to (C4, Um, U0, β, Rm) at the truth and to
  (Rm, Um, C4) at B 800k: the terminal state constrains part of the insulin-uptake combination.
* tp: column norm unchanged (0.257); with the terminal state its correlations with ti and E
  strengthen (−0.95, +0.93).

## 7. Limitations

Local (linearised) analysis at four parameter vectors; noise-free data; the terminal state is
treated as either 6 equally weighted rows or an exact constraint on the ODE solution, whereas the
SBINN imposes it on a network trajectory that satisfies the ODE only approximately. No statement
about global or structural identifiability is made here.
