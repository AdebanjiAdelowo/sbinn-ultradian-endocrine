# SBINN for the ultradian glucose-insulin model

[![Scientific CI](https://github.com/AdebanjiAdelowo/sbinn-ultradian-endocrine/actions/workflows/ci.yml/badge.svg)](https://github.com/AdebanjiAdelowo/sbinn-ultradian-endocrine/actions/workflows/ci.yml)

This repository is an independent PyTorch implementation of the systems-biology-informed neural
network (SBINN) of Yazdani, Lu, Raissi and Karniadakis (PLoS Comput Biol 2020), which infers the
physiological parameters and unobserved states of the ultradian glucose-insulin model
(Sturis et al. 1991) from glucose observations. It reproduces the paper's inverse problem and
adds a convergence and identifiability analysis that separates optimisation error from the limits
of what the data can determine.

**Headline result.** In one inverse run (Test 1, 17 unknown parameters, random start, seed 0),
extending training from the protocol budget of 600k to 800k iterations, where a convergence
criterion fixed in advance was met, reduced the median parameter error from 4.4% to 0.7%, with
16 of 17 parameters within 2.8% of the truth. The exception is $C_2$, which converged to 34.65
against a true value of 144 (76% low): the identifiability analysis finds it weakly (practically)
identifiable under this experimental design, because the glucose uptake term it controls is
saturated and its profile is flat for every $C_2$ up to about 72. A second weak direction, the
insulin-uptake combination of $C_4$, $U_0$, $C_5$, $R_m$ and $t_i$, was recovered in this run, but
its identifiability is inconclusive and untested under noise. All data are synthetic and
noise-free, the network also knows the full state at $t = 0$ and $t = 1799$ min, and the other
three runs were not extended and remain unconverged at 600k.

![Run B: each inferred parameter divided by its true value over 0 to 800k iterations; the shaded band marks the 600k to 800k extension](results/validation/identifiability/figures/fig1_parameter_trajectories_extension.png)

*Run B, each inferred parameter divided by its true value. In the 600k to 800k extension
(shaded) 16 parameters settle at 1; $C_2$ stays near 0.24.*

## Overview

The repository covers:

* **the inverse problem** of the paper (Test 1: 17 unknown parameters; Test 2: 20), in which the
  network reconstructs all six states and infers the physiological parameters;
* **a standalone forward problem** with all parameters known (an extension of the published
  methodology; the paper reports no such experiment for this model);
* **a convergence and identifiability analysis** that separates optimisation error from
  limitations of the data, using local sensitivities, a perturbation study and profile
  re-optimisation with an exact ODE solver.

All observations are synthetic and noise-free. This is an independent implementation, not the
authors' code, and the inverse protocol is a documented reproduction variant rather than an exact
reproduction of the 2020 runs.

## Model

The state vector

$$
\mathbf{x}(t) = \left[ I_p(t),\ I_i(t),\ G(t),\ h_1(t),\ h_2(t),\ h_3(t) \right]^{\top}
$$

holds plasma insulin $I_p$, remote (interstitial) insulin $I_i$, glucose $G$ and a three-stage
delay $h_1, h_2, h_3$ of plasma insulin acting on hepatic glucose production. States are amounts
(insulin in mU, glucose in mg) and time $t$ is in minutes. The governing equations are Eq. (S6) of
the paper's S4 Text:

$$
\begin{aligned}
\frac{\mathrm{d}I_p}{\mathrm{d}t} &= f_1(G) - E\left(\frac{I_p}{V_p} - \frac{I_i}{V_i}\right) - \frac{I_p}{t_p}, \\
\frac{\mathrm{d}I_i}{\mathrm{d}t} &= E\left(\frac{I_p}{V_p} - \frac{I_i}{V_i}\right) - \frac{I_i}{t_i}, \\
\frac{\mathrm{d}G}{\mathrm{d}t} &= f_4(h_3) + I_G(t) - f_2(G) - f_3(I_i)\thinspace G, \\
\frac{\mathrm{d}h_1}{\mathrm{d}t} &= \frac{I_p - h_1}{t_d}, \qquad
\frac{\mathrm{d}h_2}{\mathrm{d}t} = \frac{h_1 - h_2}{t_d}, \qquad
\frac{\mathrm{d}h_3}{\mathrm{d}t} = \frac{h_2 - h_3}{t_d}.
\end{aligned}
$$

The nonlinear terms (Eq. S7) are insulin secretion $f_1$, insulin-independent glucose uptake
$f_2$, insulin-dependent glucose uptake $f_3$ and delayed hepatic glucose production $f_4$:

$$
f_1(G) = \frac{R_m}{1 + \exp\left(-\dfrac{G}{V_g C_1} + a_1\right)},
\qquad
f_2(G) = U_b \left[ 1 - \exp\left(-\frac{G}{C_2 V_g}\right) \right],
$$

$$
f_3(I_i) = \frac{1}{C_3 V_g} \left( U_0 + \frac{U_m}{1 + (\kappa I_i)^{-\beta}} \right),
\qquad
f_4(h_3) = \frac{R_g}{1 + \exp\left[ \alpha \left( \dfrac{h_3}{C_5 V_p} - 1 \right) \right]},
\qquad
\kappa = \frac{1}{C_4} \left( \frac{1}{V_i} + \frac{1}{E\thinspace t_i} \right).
$$

The meal input is a sum of exponentially decaying pulses,

$$
I_G(t) = \sum_{j=1}^{N} m_j\thinspace k \exp\left[ k (t_j - t) \right] H(t - t_j),
$$

where $H$ is the Heaviside step function (S4 Text leaves the restriction $t \ge t_j$ implicit;
the implementation uses $H(0) = 1/2$). At each meal time $I_G$, and therefore
$\mathrm{d}G/\mathrm{d}t$, jumps by $m_j k$, while the states remain continuous.

The training window is $0 \le t \le 1799$ min, with meals $(t_j, m_j)$ of
$(300, 60)$, $(650, 40)$ and $(1100, 50)$ (min, g); a meal $(2000, 100)$ is used only for
forecasting. Meal amounts enter the equations in mg. The initial state is

$$
\mathbf{x}(0) = \left[ 36\ \mathrm{mU},\ 44\ \mathrm{mU},\ 11000\ \mathrm{mg},\ 0,\ 0,\ 0 \right]^{\top},
$$

that is, 12 µU/ml, 4 µU/ml and 110 mg/dl in the volumes $V_p$, $V_i$ and $V_g$.

### Parameters

Nominal values follow the authors' public data generator. Search ranges are those used for
inference; parameters without a stated range are inferred within $[0.2\thinspace\theta^{\ast}, 1.8\thinspace\theta^{\ast}]$
around their nominal value $\theta^{\ast}$.

| Symbol | Appears in | Description (S4 Text) | Nominal value | Search range | Inferred in |
|---|---|---|---|---|---|
| $V_p$ | Eq. (S6), $f_4$ | volume of insulin distribution in the plasma | 3 l | $[0.6, 5.4]$ (assumed) | Test 2 |
| $V_i$ | Eq. (S6), $\kappa$ | volume of the remote insulin compartment | 11 l | $[2.2, 19.8]$ (assumed) | Test 2 |
| $V_g$ | $f_1, f_2, f_3$ | volume of the glucose space | 10 l | $[2, 18]$ (assumed) | Test 2 |
| $E$ | Eq. (S6), $\kappa$ | rate constant for insulin exchange between plasma and remote compartments | 0.2 | $[0.1, 0.3]$ | Tests 1, 2 |
| $t_p$ | Eq. (S6) | time constant for plasma insulin degradation | 6 min | $[4, 8]$ | Tests 1, 2 |
| $t_i$ | Eq. (S6), $\kappa$ | time constant for remote insulin degradation | 100 min | $[60, 140]$ | Tests 1, 2 |
| $t_d$ | Eq. (S6) | delay time between plasma insulin and glucose production | 12 min | $[25/3, 50/3]$ | Tests 1, 2 |
| $k$ | $I_G$ | decay constant of the meal input | $1/120\ \mathrm{min}^{-1}$ | $[0.0016667, 0.015]$ | Tests 1, 2 |
| $R_m$ | $f_1$ | | 209 | | Tests 1, 2 |
| $a_1$ | $f_1$ | | 6.6 | | Tests 1, 2 |
| $C_1$ | $f_1$ | | 300 | | Tests 1, 2 |
| $C_2$ | $f_2$ | | 144 | | Tests 1, 2 |
| $U_b$ | $f_2$ | | 72 | | Tests 1, 2 |
| $C_3$ | $f_3$ | | 100 | fixed | never |
| $U_0$ | $f_3$ | | 4 | | Tests 1, 2 |
| $U_m$ | $f_3$ | | 90 | | Tests 1, 2 |
| $\beta$ | $f_3$ | | 1.772 | | Tests 1, 2 |
| $C_4$ | $\kappa$ | | 80 | | Tests 1, 2 |
| $R_g$ | $f_4$ | | 180 | | Tests 1, 2 |
| $\alpha$ | $f_4$ | | 7.5 | | Tests 1, 2 |
| $C_5$ | $f_4$ | | 26 | | Tests 1, 2 |

The volume ranges for Test 2 are an assumption of this implementation; the public code contains
no Test 2 configuration. The paper reports $U_0/C_3 = 0.04$ and $U_m/C_3 = 0.9$; with $C_3 = 100$
these give $U_0 = 4$ and $U_m = 90$.

## Method

### Forward and inverse problems

Write Eq. (S6) as $\mathrm{d}\mathbf{x}/\mathrm{d}t = \mathbf{f}(\mathbf{x}, t; \boldsymbol{\theta})$
with parameter vector $\boldsymbol{\theta}$, and let $T = 1799$ min.

* **Forward problem (extension).** Given all 21 parameters $\boldsymbol{\theta}$, the meals and
  $\mathbf{x}(0)$, approximate $\mathbf{x}(t)$ on $[0, T]$. No data and no terminal state are used.
* **Inverse problem (Test 1 and Test 2).** Given 362 noise-free glucose values
  $\lbrace (t_i, G_i^{\mathrm{obs}}) \rbrace_{i=1}^{362}$, the full states $\mathbf{x}(0)$ and
  $\mathbf{x}(T)$, the meal times and amounts, and the non-inferred parameters at their nominal
  values, estimate the 17 (Test 1) or 20 (Test 2) unknown parameters and reconstruct all six
  states on $[0, T]$.

### SBINN approximation

**Network.** The input time is scaled to $\tilde{t} = 0.01\thinspace t$ and expanded into the
features $\left[ \tilde{t}, \sin \tilde{t}, \sin 2\tilde{t}, \ldots, \sin 5\tilde{t} \right]$, that
is, $\sin(\ell \tilde{t})$ for $\ell = 1, \ldots, 5$. Three hidden layers of 128 swish (SiLU) units
map these features to a raw output $\mathbf{N}(t; \mathbf{w}) \in \mathbb{R}^{6}$ with network
weights $\mathbf{w}$.

**Output transform, inverse problem.** The known full state at $t = 0$ and $t = T$ is imposed
exactly, a hard version of the paper's auxiliary loss:

$$
\hat{\mathbf{x}}(t) = \mathbf{x}(0) + \frac{t}{T} \left[ \mathbf{x}(T) - \mathbf{x}(0) \right] + \tanh(t) \tanh(T - t)\thinspace \boldsymbol{\gamma} \odot \mathbf{N}(t; \mathbf{w}),
\qquad \boldsymbol{\gamma} = [1, 1, 100, 1, 1, 1].
$$

**Output transform, forward problem.** Only $\mathbf{x}(0)$ is imposed, with $\tau = 10$ min:

$$
\hat{\mathbf{x}}(t) = \mathbf{x}(0) + \tanh(t / \tau)\thinspace \boldsymbol{\gamma} \odot \mathbf{N}(t; \mathbf{w}),
\qquad \boldsymbol{\gamma} = [100, 100, 3000, 100, 100, 100].
$$

Here $\odot$ is the elementwise product and $\boldsymbol{\gamma}$ a fixed output scale.

**Parameters.** Each inferred parameter is bounded through an unconstrained variable $z_j$,

$$
\theta_j = \theta_j^{\min} + \left( \theta_j^{\max} - \theta_j^{\min} \right) \frac{\tanh z_j + 1}{2},
$$

with search range $[\theta_j^{\min}, \theta_j^{\max}]$ taken from the authors' public code (table
above).

### Training objectives

The ODE residual of the network is

$$
\mathbf{r}(t) = \frac{\mathrm{d}\hat{\mathbf{x}}}{\mathrm{d}t}(t) - \mathbf{f}\left( \hat{\mathbf{x}}(t), t; \boldsymbol{\theta} \right),
$$

with the time derivative computed in one forward-mode automatic-differentiation pass for all six
outputs. With the $N_c = 1800$ collocation times $t_n = 0, 1, \ldots, 1799$ and the $N_o = 362$
glucose observation times $t_i$ (360 distinct interior times sampled uniformly from the one-minute grid, plus $t = 0$ and $t = T$), the loss
terms are

$$
\mathcal{L}_{\mathrm{ode}}(\mathbf{w}, \boldsymbol{\theta}) = \sum_{s=1}^{6} \lambda_s\thinspace \frac{1}{N_c} \sum_{n=1}^{N_c} r_s(t_n)^2,
\qquad
\mathcal{L}_{\mathrm{data}}(\mathbf{w}) = \frac{1}{N_o} \sum_{i=1}^{N_o} \left[ \hat{G}(t_i) - G_i^{\mathrm{obs}} \right]^2,
$$

with state weights $(\lambda_1, \ldots, \lambda_6) = (1, 1, 0.01, 1, 1, 1)$ and data weight
$\lambda_{\mathrm{data}} = 0.01$.

**Inverse problem.** Stage 1: 10,000 Adam steps minimising
$\lambda_{\mathrm{data}} \mathcal{L}_{\mathrm{data}}$ over $\mathbf{w}$ only. Stage 2: 600,000 Adam
steps with a new optimiser, minimising

$$
\mathcal{L}(\mathbf{w}, \mathbf{z}) = \lambda_{\mathrm{data}}\thinspace \mathcal{L}_{\mathrm{data}}(\mathbf{w}) + \mathcal{L}_{\mathrm{ode}}\left( \mathbf{w}, \boldsymbol{\theta}(\mathbf{z}) \right)
$$

jointly over the network weights $\mathbf{w}$ and the parameter variables $\mathbf{z}$, at a
constant learning rate of $10^{-3}$. The paper's Table 1 lists 2,000 + 600,000 and the public code
uses 10,000 + up to 1,000,000.

**Forward problem.** 200,000 Adam steps minimising
$\mathcal{L}_{\mathrm{ode}}(\mathbf{w}, \boldsymbol{\theta}^{\ast})$ with all parameters fixed at
their nominal values $\boldsymbol{\theta}^{\ast}$, learning rate $10^{-3}$ halved every 50,000
steps.

In the training residual, $\kappa I_i$ is clamped below at $10^{-3}$ before the power
$(\kappa I_i)^{-\beta}$ is taken, as in the authors' TensorFlow code.

### Reference solution

The reference solution integrates Eq. (S6) with DOP853 at relative tolerance $10^{-13}$
(absolute tolerance scaled by $[100, 100, 10^{4}, 100, 100, 100]$), restarted at every meal so no
step crosses a jump of $I_G$. A Radau cross-check agrees to within $4.8\times 10^{-12}$ relative.

### Information available to the network

| Information | Forward problem | Inverse problem (Test 1, Test 2) |
|---|---|---|
| Model parameters | all 21 known | 17 or 20 inferred, the rest fixed |
| Full state $\mathbf{x}(0)$ | imposed exactly | imposed exactly |
| Full state $\mathbf{x}(1799)$ | not used | **imposed exactly** |
| Glucose observations | none | 362 values: 360 random interior times plus $t = 0$ and $t = 1799$ |
| Interior $I_p, I_i, h_1, h_2, h_3$ | never observed | never observed |
| Meals | $t_j$, $m_j$ and $k$ known | $t_j$ and $m_j$ known; $k$ inferred |

The inverse problem therefore uses the known full states at both ends of the window in addition
to the glucose observations.

**Initialisation.** The public code initialises every parameter at the centre of its search
range ($z_j = 0$). Because the ranges are centred on the truth, 16 of the 17 Test 1 parameters
then start exactly at the ground truth here (15 of 17 in the public code). Run A uses this
centred start and is a replication benchmark only; runs B to D start uniformly in the inner 80%
of each range.

### Error measures

For a state $x_s$ with approximation $`\hat{x}_s`$ on an evaluation set $`\lbrace t_n \rbrace_{n=1}^{N}`$,
and a parameter with estimate $\hat{\theta}_j$ and true value $\theta_j^{\ast}$,

$$
\varepsilon_s = \frac{\lVert \hat{x}_s - x_s \rVert_2}{\lVert x_s \rVert_2}
= \left( \frac{\sum_{n=1}^{N} \left[ \hat{x}_s(t_n) - x_s(t_n) \right]^2}{\sum_{n=1}^{N} x_s(t_n)^2} \right)^{1/2},
\qquad
e_j = \frac{\lvert \hat{\theta}_j - \theta_j^{\ast} \rvert}{\theta_j^{\ast}}.
$$

"Relative $L^2$" below is $\varepsilon_s$, and "parameter error" is $e_j$.

## Results

### Forward problem

With all parameters known and only $\mathbf{x}(0)$ imposed, the relative $L^2$ error $\varepsilon_s$
at 18,191 unseen interior times (interpolation inside $[0, 1799]$ min) is $8.7\times 10^{-5}$ ($I_i$) to
$1.8\times 10^{-4}$ ($I_p$), with glucose at $1.3\times 10^{-4}$. These errors equal the errors at the collocation points.
Outside the training window the network fails (17% to 55% relative $L^2$ for $1799 < t < 2000$ min),
so forecasts are made with the ODE instead.

### Inverse problem at the protocol budget (600k iterations)

| Run | Setting | Median parameter error | Parameters within 10% |
|---|---|---|---|
| A | Test 1, centred start | 3.1% | 16 of 17 |
| B | Test 1, random start, seed 0 | 4.4% (from 40.1%) | 13 of 17 |
| C | Test 1, random start, seed 1 | 6.4% (from 24.0%) | 10 of 17 |
| D | Test 2, random start, seed 0 | 8.6% | 11 of 20 |
| Paper | Test 1 (Table 5) | 5.2% | 12 of 17 |

$C_2$ ends at 34.7 to 35.7 in every run, about 76% below its true value of 144; the paper's
estimates are also low (52.6 in Test 1, 44.9 in Test 2). The glucose observations are fitted to
an RMSE of 0.4 to 1.2 mg. **These 600k values are not converged estimates**: the parameters were
still moving at the end of training.

### Convergence

Let $\boldsymbol{\theta}^{(n)}$ be the parameter vector after $n$ stage-2 iterations. The
parameter drift over a window of $5 \times 10^{4}$ iterations is

$$
\Delta(n) = \max_{j} \frac{\left\lvert \theta_j^{(n)} - \theta_j^{(n - 5 \times 10^{4})} \right\rvert}{\left\lvert \theta_j^{(n)} \right\rvert}.
$$

At 600k iterations $\Delta$ was 5.8% to 12.5% in every run, with 6 to 12 parameters still changing
by more than 1%, while the loss showed no significant trend. A convergence criterion was fixed
before any further training: $\Delta(n) \le 0.01$, and no significant trend in the total and
glucose losses over the same window (the 95% confidence interval of the least-squares slope of
$\ln \mathcal{L}$ against $n$ contains zero).

**Only run B was extended**, from 600k to 700k to 800k iterations, with identical settings. Its
drift fell from 9.5% to 2.6% to 0.87% per 50k, meeting the criterion at 800k.

| Run B | 600k | 800k |
|---|---|---|
| Median parameter error | 4.4% | 0.7% |
| Parameters within 2.8% of the truth | 5 of 17 | **16 of 17** |
| $C_2$ | -75.9% | -75.9% |
| Latent states, maximum relative $L^2$ (unseen interior times) | $3.7\times 10^{-2}$ | $7.8\times 10^{-3}$ |
| Glucose forecast after the unseen 100 g meal, relative $L^2$ | $4.9\times 10^{-3}$ | $7.8\times 10^{-4}$ |

Most of the 600k parameter error was therefore incomplete optimisation, and a flat loss was not
evidence of converged parameters. Runs A, C and D and Test 2 were not extended. The parameter
trajectories are shown in the figure at the top of this page.

### Identifiability of $C_2$

The ODE solution gives the local sensitivity matrix of the glucose observations in log-parameter coordinates

$$
S_{ij} = \frac{1}{\sqrt{362}\thinspace G_{\mathrm{ref}}} \frac{\partial G(t_i; \boldsymbol{\theta})}{\partial \ln \theta_j},
\qquad i = 1, \ldots, 362, \quad j = 1, \ldots, 17,
$$

with $G_{\mathrm{ref}}$ the RMS of $G$ on $[0, 1799]$. The derivatives use the complex-step method through the ODE
solution. The singular values of $S$ are $\sigma_1 \ge \cdots \ge \sigma_{17}$, its numerical rank
is the number of $\sigma_m > 10^{-6} \sigma_1$, and $\operatorname{cond}(S) = \sigma_1 / \sigma_{17}$.

**Sensitivity.** At the true parameters $S$ has full numerical rank 17 with
  $\operatorname{cond}(S) = 2.5 \times 10^{4}$. The weakest direction is essentially the $C_2$
  axis; the glucose sensitivity to $C_2$ is 39 times below that of any other parameter.

**Saturation.** On the true trajectory $u(t) = G(t)/(C_2 V_g)$ lies between 5.75 and 13.0, so
  $f_2 = U_b (1 - e^{-u})$ is already within 0.32% of its plateau $U_b$. Lowering $C_2$ can remove
  at most $U_b e^{-u_{\min}} \approx 0.23$ mg/min of uptake.

**Profiles.** For fixed $C_2 = c$, the other 16 parameters are re-fitted with the exact ODE
  solver by bounded least squares, and the profile is the glucose misfit at the fit,

$$
P_{C_2}(c) = \left( \frac{1}{362} \sum_{i=1}^{362} \left[ G(t_i; \hat{\boldsymbol{\theta}}(c)) - G_i^{\mathrm{obs}} \right]^2 \right)^{1/2},
$$

$\hat{\boldsymbol{\theta}}(c)$ is the better of two local fits within the search ranges at fixed $C_2=c$. The profile
  has a unique minimum at the truth, but a glucose misfit of only 0.16 mg for every $C_2$ from
  the lower bound up to about 72, below the SBINN's own glucose misfit (0.65 to 1.0 mg). The
  $t_p$ profile, by contrast, has a sharp minimum at the truth. Profile fits that also impose
  $\mathbf{x}(1799)$ partly stopped at their evaluation cap (27 of 34) and are upper bounds.

**Terminal state.** Imposing $\mathbf{x}(1799)$ exactly fixes 6 parameter combinations but does
  not constrain $C_2$.

$C_2$ is therefore weakly (practically) identifiable under this experimental design. This
analysis does not establish structural non-identifiability; no global or structural test was
performed.

![Profile of C2](results/validation/identifiability/figures/fig7_profile_C2.png)

### State reconstruction and forecasting

At 800k, run B reconstructs the five never-observed states with relative $L^2$ errors of $4.1\times 10^{-3}$ to
$7.8\times 10^{-3}$ at unseen interior times, and glucose with $1.3\times 10^{-4}$. Forecasts integrate the ODE from the
known $\mathbf{x}(1799)$ with the inferred parameters, including the 100 g meal at 2000 min that
was never used in training. Accurate glucose fitting and forecasting coexist with the 76% error in
$C_2$, so an accurate glucose fit is not by itself evidence of accurate physiological parameters.

## Limitations

* Synthetic, noise-free observations only.
* The inverse problems know the full six-dimensional state at $t = 0$ and $t = 1799$.
* One seed per configuration; only run B was extended beyond 600k.
* Local sensitivity analysis and two coarse profiles; no global identifiability analysis.
* The protocol follows the authors' public code (`lu-group/sbinn` at `2d2639a`), which
  accompanies a 2023 book chapter and is not verified to be the code used for the 2020 paper.
* Training checkpoints and the reference PDFs are not included in this repository (see
  [Reproducing the experiments](#reproducing-the-experiments)).

## Installation

Requires Python 3.11 or 3.12 and [uv](https://docs.astral.sh/uv/). Dependencies (NumPy, SciPy,
Matplotlib, PyTorch, pytest) are pinned in `uv.lock`.

```bash
uv sync
uv run pytest -q          # 43 deterministic CPU tests, no network access
```

## Reproducing the experiments

All runs are CPU-only. On the original machine the forward run took 43 min and each inverse run
about 3.7 h (4 threads).

```bash
# forward problem (extension)
uv run python scripts/run_experiment.py --name forward_ic --problem forward --iters 200000 --lr-decay-every 50000

# inverse runs A to D (locked protocol, docs/audit/INVERSE_EXPERIMENT_PROTOCOL.md)
uv run python scripts/run_experiment.py --name m3A_t1_center    --problem inverse --params test1 --init center --iters 600000
uv run python scripts/run_experiment.py --name m3B_t1_random_s0 --problem inverse --params test1 --init random --seed 0 --iters 600000
uv run python scripts/run_experiment.py --name m3C_t1_random_s1 --problem inverse --params test1 --init random --seed 1 --iters 600000
uv run python scripts/run_experiment.py --name m3D_t2_random_s0 --problem inverse --params test2 --init random --seed 0 --iters 600000

# controlled extension of run B
uv run python scripts/run_experiment.py --name m4B_ext700k --problem inverse --params test1 --init random --seed 0 --iters 700000 \
    --extend-from runs/m3B_t1_random_s0/checkpoints/ckpt_final.pt
uv run python scripts/run_experiment.py --name m4B_ext800k --problem inverse --params test1 --init random --seed 0 --iters 800000 \
    --extend-from runs/m4B_ext700k/checkpoints/ckpt_final.pt
```

Each run writes checkpoints to `runs/<name>/` (not tracked) and summaries to `results/<name>/`.
Interrupted runs resume from their latest checkpoint when the same command is repeated.

Evaluation and analysis scripts, each documented in its docstring:

| Script | Purpose | Needs checkpoints in `runs/` |
|---|---|---|
| `scripts/validate_forward.py` | forward validation against the reference solution | yes |
| `scripts/evaluate_inverse.py` | parameter, state, residual and forecast metrics | yes |
| `scripts/convergence_diagnostics.py` | parameter drift and loss-trend windows | yes |
| `scripts/sensitivity_analysis.py` | complex-step sensitivity matrices and SVD | yes (estimates of run B) |
| `scripts/profile_analysis.py` | $C_2$ and $t_p$ profiles with the ODE solver | yes (start values) |
| `scripts/c2_investigation.py` | $C_2$ saturation and perturbation study | no |
| `scripts/make_figures.py`, `scripts/*_figures.py` | figures from saved results | partly |

The published `results/` directory contains every summary, metric table and figure used in the
reports; `results/SHA256SUMS` lists their hashes (`shasum -a 256 -c results/SHA256SUMS`). The
helper scripts `scripts/lanes.sh`, `scripts/launch_m3.sh` and `scripts/launch_m4_extension.sh`
record how the original runs were launched; they assume the original machine's interpreter
location, so the `uv run` commands above are the portable equivalent.

## Repository structure

```
src/sbinn_ultradian/
  model.py          ultradian ODE, nominal parameters, reference simulator
  sbinn.py          network, bounded parameters, ODE residual, two-stage training
  checkpoint.py     atomic, verified checkpoints and resume
  evaluation.py     reference solutions, evaluation sets, metrics, residuals
  sensitivity.py    complex-step sensitivities
scripts/            experiments, evaluation, analysis and figure scripts
tests/              deterministic CPU tests, including short forward and inverse smoke runs
.github/workflows/  Scientific CI: the test suite on CPU from uv.lock, network disabled
results/            run summaries, histories, metrics and figures
docs/audit/         technical reports: reference comparison, forward validation,
                    inverse reproduction, convergence, sensitivity, profiles
docs/STATUS.md      run log and summary of all results
docs/REDACTIONS.md  provenance of path redactions in seven result files
```

Main reports: [inverse reproduction](docs/audit/MILESTONE_3_INVERSE_REPRODUCTION.md),
[forward validation](docs/audit/MILESTONE_2_FORWARD_VALIDATION.md),
[convergence analysis](docs/audit/CONVERGENCE_ANALYSIS.md),
[parameter sensitivity](docs/audit/PARAMETER_SENSITIVITY.md),
[profile analysis](docs/audit/PROFILE_ANALYSIS.md),
[identifiability summary](docs/audit/MILESTONE_4_IDENTIFIABILITY.md),
[reference comparison](docs/audit/REFERENCE_COMPARISON.md).

## Possible extensions

* Noisy and sparser glucose observations.
* An inverse problem without the terminal state $\mathbf{x}(1799)$.
* Extending runs A, C, D and Test 2 under the same convergence criterion, with more seeds.
* Learning-rate decay or second-order optimisers to shorten convergence.
* Meal inputs that drive glucose towards the knee of $f_2$, making $C_2$ informative.
* Global structural identifiability analysis (for example with SIAN).

## References

1. Yazdani A, Lu L, Raissi M, Karniadakis GE. Systems biology informed deep learning for
   inferring parameters and hidden dynamics. PLoS Comput Biol. 2020; 16(11): e1007575.
   doi:10.1371/journal.pcbi.1007575
2. Sturis J, Polonsky KS, Mosekilde E, Van Cauter E. Computer model for mechanisms underlying
   ultradian oscillations of insulin and glucose. Am J Physiol Endocrinol Metab. 1991; 260(5):
   E801-E809.
3. Daneker M, Zhang Z, Karniadakis GE, Lu L. Systems biology: identifiability analysis and
   parameter identification via systems-biology-informed neural networks. Methods Mol Biol. 2023;
   2634: 87-105. doi:10.1007/978-1-0716-3008-2_4
4. Authors' public code: [lu-group/sbinn](https://github.com/lu-group/sbinn), commit `2d2639a`
   (Apache-2.0). Used as a reference for nominal values, search ranges and the training
   schedule; no code was copied.
5. Raue A, Kreutz C, Maiwald T, et al. Structural and practical identifiability analysis of
   partially observed dynamical models by exploiting the profile likelihood. Bioinformatics.
   2009; 25(15): 1923-1929.

## License

MIT. See [LICENSE](LICENSE).
