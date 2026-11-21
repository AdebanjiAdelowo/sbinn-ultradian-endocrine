# Local parameter sensitivity

Date: 2026-11-18. Tools: `src/sbinn_ultradian/sensitivity.py`, `scripts/sensitivity_analysis.py`,
`scripts/c2_investigation.py`. Output: `results/validation/identifiability/sensitivity/`
(`sensitivity_report.json`, `singular_values.csv`, `sensitivity_norms.csv`, `fd_validation.csv`,
`S_A_*.npy`, `S_B_*.npy`) and `results/validation/identifiability/c2/`. Synthetic, noise-free data.

**A local sensitivity analysis describes the linearised map from parameters to observations at
one parameter vector. A small singular value means weak local information, not structural
non-identifiability, which is a global property of the model and observation map.**

## 1. Method

* Model: Eq. (S6), the 17 Test 1 parameters; $V_p$, $V_i$, $V_g$, $C_3$ fixed; $x(0)$ and the three training
  meals as in the experiments.
* Coordinates: $\phi_j=\ln\theta_j$ (all parameters are positive), so every column is a response to a
  relative parameter change and units cancel.
* Derivatives: **complex step** through the entire DOP853 solution (rtol $10^{-11}$, restart at
  meals): $\ln\theta_j\to\ln\theta_j+i\times10^{-20}$ and $S=\operatorname{Im}(x)/10^{-20}$. The right-hand side is analytic in states and
  parameters (the Heaviside factor depends on real time only). **Validated** against central
  differences (rtol $10^{-12}$) for $C_2$, $t_p$, E, k, $U_b$, $\beta$, $t_i$ at the truth: maximum relative difference in
  G $3.2\times 10^{-8}$ to $9.7\times 10^{-7}$ with step $10^{-4}$ in $\ln\boldsymbol{\theta}$ (`fd_validation.csv`; 3 FD steps tested); unit tests in
  `tests/test_sensitivity.py`.
* Matrix: $S_{ij}=(\partial G(t_i)/\partial\ln\theta_j)/G_{\mathrm{ref}}$ over the 362 glucose observation times
  ($G_{\mathrm{ref}}$ = RMS of G on [0, 1799] = 11,240 mg), divided by $\sqrt{362}$. A singular value $\sigma$ is therefore the
  RMS relative change of the glucose observations per unit (e-fold) change of the parameters along
  its singular direction.
* Numerical rank tolerance: $\sigma_k > 10^{-6}\sigma_1$, set by the verified derivative accuracy ($\le 10^{-6}$
  relative); "practical" counts at $10^{-3}$ and $10^{-2}$ are also reported.
* Points: the truth (primary) and run B's parameter vectors at 600k, 700k and 800k.

## 2. Parameter-wise sensitivity (truth, glucose only)

Column norms (RMS relative change of G per e-fold change of the parameter):

$a_1$ 1.53, $C_1$ 0.957, $R_g$ 0.363, $t_d$ 0.321, $\beta$ 0.261, **$t_p$ 0.257**, $R_m$ 0.256, $C_5$ 0.206, $C_4$ 0.201,
$U_m$ 0.164, $U_b$ 0.143, k 0.134, $t_i$ 0.105, $U_0$ 0.0768, $\alpha$ 0.0668, E 0.0658, **$C_2$ 0.00169**.

$C_2$ is 39 times less sensitive than the next parameter (E); $t_p$ is among the more sensitive
parameters. At B's estimates $C_2$'s column norm is $3.0\times 10^{-11}$ ($C_2 \approx 35$, see §5).

Time variation (`fig4_sensitivity_heatmap`): k has zero sensitivity before the first meal and
peaks at $t = 320$ min (just after it); $a_1$ dominates the first 300 min (peak at $t = 92$); $t_p$ is
sensitive throughout (RMS 0.24 before, 0.28 after the first meal); $C_2$'s sensitivity is largest in
the glucose troughs (peak $4.7\times 10^{-3}$ at $t = 1344$), where $G/(C_2 V_g)$ is smallest.

## 3. Singular values and weak directions

| Point | Config | $\sigma_k/\sigma_1$ (smallest three) | Condition number | Rank ($10^{-6}$) | Rank ($10^{-3}$) |
|---|---|---|---|---|---|
| truth | A: glucose only | $1.0\times 10^{-3}$, $4.1\times 10^{-4}$, $4.0\times 10^{-5}$ | $2.5\times 10^{4}$ | 17 | 15 |
| B 600k | A | $9.5\times 10^{-4}$, $4.1\times 10^{-4}$, $3.3\times 10^{-12}$ | $3.0\times 10^{11}$ | 16 | 14 |
| B 700k | A | $1.0\times 10^{-3}$, $4.1\times 10^{-4}$, $3.3\times 10^{-12}$ | $3.0\times 10^{11}$ | 16 | 15 |
| B 800k | A | $1.0\times 10^{-3}$, $4.1\times 10^{-4}$, $3.3\times 10^{-12}$ | $3.0\times 10^{11}$ | 16 | 15 |

Weakest right singular vectors (largest components):

| Point | Weakest | Second weakest |
|---|---|---|
| truth | $C_2$ +1.00 ($U_0$ $-0.06$, $U_b$ +0.04) | $C_4$ $-0.54$, $U_0$ $-0.50$, $C_5$ $-0.48$, $R_m$ $-0.27$, $t_i$ +0.25 |
| B 800k | $C_2$ +1.00 (others $\le 0.005$) | $C_4$ $-0.55$, $U_0$ $-0.49$, $C_5$ $-0.48$, $R_m$ $-0.26$, $t_i$ +0.25 |

The weakest direction is essentially the $C_2$ axis; the second is an insulin-uptake combination
($C_4$, $U_0$, $C_5$ in $f_3$ and the $\kappa$ term, with $R_m$ and $t_i$), consistent with these being the slowest
parameters to settle in training ($C_4$ was the last parameter to fall below 1% drift).

## 4. Pairwise correlations (truth, from the pseudo-inverse of the Fisher information SᵀS)

Strongest, glucose only: $C_2$–$`U_b`$ +0.93, $t_p$–$`t_d`$ $-0.92$, $C_1$–$`C_4`$ $-0.92$, $C_4$–$`C_5`$ +0.90, $C_1$–$`\alpha`$ +0.89,
$C_4$–$`\alpha`$ $-0.86$, $a_1$–$`C_5`$ +0.86, $t_p$–$`U_b`$ $-0.85$. $t_p$'s strongest partners: $t_d$ $-0.92$, $U_b$ $-0.85$, $t_i$ $-0.84$.
With the terminal state added: $C_2$–$`U_b`$ +0.95, $t_p$–$`t_i`$ $-0.95$, $C_4$–$`U_m`$ +0.95, $t_p$–$`t_d`$ $-0.93$, $C_4$–$`\beta`$ $-0.93$,
E–$`t_p`$ +0.93. These pairs are the directions along which the inverse runs drifted together
(E up, $t_p$ to its bound, $t_i$ down in Milestone 3).

## 5. $C_2$

$f_2(G)=U_b(1-e^{-u})$ with $u=G/(C_2 V_g)$ and $\partial f_2/\partial\ln C_2=-U_b u e^{-u}$.

| Quantity on the true trajectory, $t\in[0,1799]$ | $C_2 = 144$ (truth) | $C_2 = 35$ (inferred) |
|---|---|---|
| u = $G/(C_2 V_g)$ | 5.75 to 13.0 | 23.7 to 53.6 |
| min $f_2/U_b$ | 0.99683 | $1-5\times 10^{-11}$ |
| max $\lvert\partial f_2/\partial\ln C_2\rvert$ [mg/min] | 1.31 | $8.9\times 10^{-8}$ |
| max deficit $U_b e^{-u}$ [mg/min] | 0.228 | $3.8\times 10^{-9}$ |
| RMS relative sensitivity of G to $\ln C_2$ | $1.7\times 10^{-3}$ | $3.9\times 10^{-11}$ |
| same for $I_p$, $I_i$, $h_1$, $h_2$, $h_3$ | $3.4\times 10^{-3}$, $2.3\times 10^{-3}$, $3.1\times 10^{-3}$, $2.9\times 10^{-3}$, $2.6\times 10^{-3}$ | $4.6\times 10^{-11}$ to $7.3\times 10^{-11}$ |

$C_2$ perturbations with every other parameter, $x(0)$ and the meals true (`c2_perturbation.csv`,
`fig6_c2_perturbation`): relative $L^2$ change of G on [0, 1799] versus $C_2 = 144$ is

| $C_2$ | 28.8 | 35 | 50 | 72 | 100 | 200 | 259.2 |
|---|---|---|---|---|---|---|---|
| G rel $L^2$ | $2.68\times 10^{-4}$ | $2.68\times 10^{-4}$ | $2.68\times 10^{-4}$ | $2.67\times 10^{-4}$ | $2.51\times 10^{-4}$ | $1.28\times 10^{-3}$ | $4.05\times 10^{-3}$ |

Mathematically: at the true glucose levels $f_2$ is already within 0.32% of its plateau $U_b$, so
lowering $C_2$ can only remove a deficit of at most 0.23 mg/min (a 0.027% relative change of G),
and below $C_2 \approx 70$ that deficit is already gone; all such values produce the same trajectory.
Raising $C_2$ above the truth moves u toward the knee of the exponential and changes G more. The
data therefore constrain $C_2$ from above more than from below, and at $C_2 \approx 35$ the local gradient
is zero to $10^{-10}$: an optimiser that has moved $C_2$ below about 70 receives no signal to move it
back. Compensation by other parameters is quantified in PROFILE_ANALYSIS.md.

## 6. Observation configurations

Config A: glucose at the 362 observation times. Config B: A plus the full state at $t = 1799$ (the
SBINN's terminal constraint). The full state at $t = 0$ contributes nothing: its sensitivity rows
are identically zero (maximum $\lvert\partial\mathbf{x}(0)/\partial\boldsymbol{\theta}\rvert=0$), so it is not counted as information about θ.

| Point | A: cond | B soft (6 rows, equal weight): cond | B hard: rank of terminal rows | B hard: dim of remaining space | B hard: cond of glucose in that space |
|---|---|---|---|---|---|
| truth | $2.5\times 10^{4}$ | $2.3\times 10^{4}$ | 6 | 11 | $1.8\times 10^{3}$ |
| B 800k | $3.0\times 10^{11}$ | $2.7\times 10^{11}$ | 6 | 11 | $2.9\times 10^{10}$ |

* Imposing $x(1799)$ exactly fixes 6 independent parameter combinations (singular values of the
  terminal rows relative to the first: 1, 0.53, 0.10, 0.023, 0.0042, $10^{-4}$), leaving an
  11-dimensional space for the glucose data, where the conditioning improves from $2.5\times 10^{4}$ to $1.8\times 10^{3}$
  at the truth.
* As 6 equally weighted rows among 368 the terminal state changes almost nothing (cond $2.5\times 10^{4}$ →
  $2.3\times 10^{4}$; $C_2$ and $t_p$ column norms change by 0.6%). Its value comes from being exact, which is what
  the SBINN's hard constraint does.
* The weakest direction remains the $C_2$ axis in every configuration; the terminal state does not
  resolve $C_2$ (its column norm is unchanged, and at $C_2 \approx 35$ the hard-constraint conditioning is still
  $2.9\times 10^{10}$).
* The second weak direction changes from ($C_4$, $U_0$, $C_5$) to ($C_4$, $U_m$, $U_0$, $\beta$, $R_m$) at the truth and to
  ($R_m$, $U_m$, $C_4$) at B 800k: the terminal state constrains part of the insulin-uptake combination.
* $t_p$: column norm unchanged (0.257); with the terminal state its correlations with $t_i$ and E
  strengthen ($-0.95$, +0.93).

## 7. Limitations

Local (linearised) analysis at four parameter vectors; noise-free data; the terminal state is
treated as either 6 equally weighted rows or an exact constraint on the ODE solution, whereas the
SBINN imposes it on a network trajectory that satisfies the ODE only approximately. No statement
about global or structural identifiability is made here.
