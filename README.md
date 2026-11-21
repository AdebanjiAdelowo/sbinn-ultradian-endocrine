# SBINN for the ultradian glucose-insulin model

A PyTorch implementation and analysis of the systems-biology-informed neural network (SBINN)
of Yazdani, Lu, Raissi and Karniadakis (PLoS Comput Biol 2020) applied to the ultradian
endocrine model of glucose-insulin interaction (Sturis et al. 1991). The repository covers:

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

The state x = [I_p, I_i, G, h_1, h_2, h_3] holds plasma insulin, remote (interstitial) insulin,
glucose and a three-stage delay of plasma insulin acting on hepatic glucose production. States
are amounts (insulin in mU, glucose in mg) and time is in minutes (Eq. S6 of the paper's S4 Text):

```
dI_p/dt = f1(G) - E (I_p/V_p - I_i/V_i) - I_p/t_p
dI_i/dt = E (I_p/V_p - I_i/V_i) - I_i/t_i
dG/dt   = f4(h_3) + I_G(t) - f2(G) - f3(I_i) G
dh_1/dt = (I_p - h_1)/t_d,   dh_2/dt = (h_1 - h_2)/t_d,   dh_3/dt = (h_2 - h_3)/t_d
```

with insulin secretion f1, insulin-independent uptake f2(G) = U_b (1 - exp(-G/(C_2 V_g))),
insulin-dependent uptake f3, hepatic production f4, and the meal input
I_G(t) = sum_j m_j k exp(k (t_j - t)) for t > t_j. The training window is 0 to 1799 min, with
meals of 60, 40 and 50 g at 300, 650 and 1100 min; a 100 g meal at 2000 min is used only for
forecasting. Nominal values follow the authors' public data generator (k = 1/120 per min,
U_m = 90).

## Method

* **Network.** Input features t~ = 0.01 t and sin(k t~) for k = 1..5; three hidden layers of 128
  swish (SiLU) units; six outputs.
* **Output transform, inverse problem.**
  x(t) = x_0 + (t/T)(x_T - x_0) + tanh(t) tanh(T - t) s * N(t), with T = 1799 and
  s = [1, 1, 100, 1, 1, 1]. This imposes the known full state at t = 0 and t = 1799 exactly,
  a hard version of the paper's auxiliary loss.
* **Output transform, forward problem.** x(t) = x_0 + tanh(t/10) s * N(t): only x(0) is imposed.
* **Loss.** ODE residuals at the 1,800 collocation times t = 0, 1, ..., 1799 with weights
  [1, 1, 0.01, 1, 1, 1], plus the glucose misfit with weight 0.01. Time derivatives use one
  forward-mode automatic-differentiation pass for all six outputs.
* **Parameters.** Each inferred parameter is bounded,
  p = lo + (hi - lo)(tanh r + 1)/2, with search ranges taken from the authors' public code.
* **Training.** Stage 1: 10,000 Adam steps on the data only. Stage 2: 600,000 joint Adam steps on
  network and parameters, learning rate 1e-3. The paper's Table 1 lists 2,000 + 600,000 and the
  public code uses 10,000 + up to 1,000,000.
* **Reference solution.** DOP853 with rtol 1e-13, restarted at every meal; a Radau cross-check
  agrees to within 4.8e-12 relative.

### Information available to the network

| Information | Forward problem | Inverse problem (Test 1, Test 2) |
|---|---|---|
| Model parameters | all 21 known | 17 or 20 inferred, the rest fixed |
| Full state x(0) | imposed exactly | imposed exactly |
| Full state x(1799) | not used | **imposed exactly** |
| Glucose observations | none | 362 values: 360 random interior times plus t = 0 and t = 1799 |
| Interior I_p, I_i, h_1, h_2, h_3 | never observed | never observed |
| Meals | times, amounts and k known | times and amounts known; k inferred |

The inverse problem therefore uses the known full states at both ends of the window in addition
to the glucose observations.

**Initialisation.** The public code initialises every parameter at the centre of its search
range. Because the ranges are centred on the truth, 16 of the 17 Test 1 parameters then start
exactly at the ground truth here (15 of 17 in the public code). Run A uses this centred start and
is a replication benchmark only; runs B to D start uniformly in the inner 80% of each range.

## Results

### Forward problem

With all parameters known and only x(0) imposed, the relative L2 error at 18,191 unseen interior
times (interpolation inside [0, 1799] min) is 8.7e-5 (I_i) to 1.8e-4 (I_p), with glucose at
1.3e-4. These errors equal the errors at the collocation points. Outside the training window the
network fails (17% to 55% relative L2 between 1799 and 2000 min), so forecasts are made with the
ODE instead.

### Inverse problem at the protocol budget (600k iterations)

| Run | Setting | Median parameter error | Parameters within 10% |
|---|---|---|---|
| A | Test 1, centred start | 3.1% | 16 of 17 |
| B | Test 1, random start, seed 0 | 4.4% (from 40.1%) | 13 of 17 |
| C | Test 1, random start, seed 1 | 6.4% (from 24.0%) | 10 of 17 |
| D | Test 2, random start, seed 0 | 8.6% | 11 of 20 |
| Paper | Test 1 (Table 5) | 5.2% | 12 of 17 |

C2 ends at 34.7 to 35.7 in every run, about 76% below its true value of 144; the paper's
estimates are also low (52.6 in Test 1, 44.9 in Test 2). The glucose observations are fitted to
an RMSE of 0.4 to 1.2 mg. **These 600k values are not converged estimates**: the parameters were
still moving at the end of training.

### Convergence

At 600k iterations the largest relative parameter change over the last 50k iterations was 5.8%
to 12.5% in every run, with 6 to 12 parameters still changing by more than 1%, while the loss
showed no significant trend. A convergence criterion was fixed before any further training:
maximum parameter drift of at most 1% per 50k iterations, and no significant trend in the total
and glucose losses.

**Only run B was extended**, from 600k to 700k to 800k iterations, with identical settings. Its
drift fell from 9.5% to 2.6% to 0.87% per 50k, meeting the criterion at 800k.

| Run B | 600k | 800k |
|---|---|---|
| Median parameter error | 4.4% | 0.7% |
| Parameters within 2.8% of the truth | 5 of 17 | **16 of 17** |
| C2 | -75.9% | -75.9% |
| Latent states, maximum relative L2 (unseen interior times) | 3.7e-2 | 7.8e-3 |
| Glucose forecast after the unseen 100 g meal, relative L2 | 4.9e-3 | 7.8e-4 |

Most of the 600k parameter error was therefore incomplete optimisation, and a flat loss was not
evidence of converged parameters. Runs A, C and D and Test 2 were not extended.

![Run B parameter trajectories over 0 to 800k iterations](results/validation/identifiability/figures/fig1_parameter_trajectories_extension.png)

### Identifiability of C2

* **Sensitivity.** In log-parameter coordinates the local sensitivity matrix of the glucose
  observations has full numerical rank 17 at the true parameters (tolerance 1e-6 of the largest
  singular value), with condition number 2.5e4. The weakest direction is essentially the C2
  axis; the glucose sensitivity to C2 is 39 times below that of any other parameter.
* **Saturation.** On the true trajectory G/(C_2 V_g) lies between 5.75 and 13.0, so f2 is
  already within 0.32% of its plateau U_b. Lowering C2 can remove at most 0.23 mg/min of uptake.
* **Profiles.** Re-fitting the other 16 parameters with the exact ODE solver for fixed C2 gives a
  unique minimum at the truth, but a glucose misfit of only 0.16 mg for every C2 from the lower
  bound up to about 72, below the SBINN's own glucose misfit (0.65 to 1.0 mg). The tp profile, by
  contrast, has a sharp minimum at the truth. Profile fits that also impose x(1799) partly stopped
  at their evaluation cap (27 of 34) and are upper bounds.
* **Terminal state.** Imposing x(1799) exactly fixes 6 parameter combinations but does not
  constrain C2.

C2 is therefore weakly (practically) identifiable under this experimental design. This analysis
does not establish structural non-identifiability; no global or structural test was performed.

![Profile of C2](results/validation/identifiability/figures/fig7_profile_C2.png)

### State reconstruction and forecasting

At 800k, run B reconstructs the five never-observed states with relative L2 errors of 4.1e-3 to
7.8e-3 at unseen interior times, and glucose with 1.3e-4. Forecasts integrate the ODE from the
known x(1799) with the inferred parameters, including the 100 g meal at 2000 min that was never
used in training. Accurate glucose fitting and forecasting coexist with the 76% error in C2, so
an accurate glucose fit is not by itself evidence of accurate physiological parameters.

## Limitations

* Synthetic, noise-free observations only.
* The inverse problems know the full six-dimensional state at t = 0 and t = 1799.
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
uv run pytest -q          # 40 deterministic CPU tests, no network access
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
| `scripts/profile_analysis.py` | C2 and tp profiles with the ODE solver | yes (start values) |
| `scripts/c2_investigation.py` | C2 saturation and perturbation study | no |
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
tests/              deterministic CPU tests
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
* An inverse problem without the terminal state x(1799).
* Extending runs A, C, D and Test 2 under the same convergence criterion, with more seeds.
* Learning-rate decay or second-order optimisers to shorten convergence.
* Meal inputs that drive glucose towards the knee of f2, making C2 informative.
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
