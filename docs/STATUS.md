# Project status and run log

Scope: reproduction of the systems-biology-informed neural network (SBINN) of Yazdani et al.
(2020) for the ultradian glucose-insulin model, covering the inverse problem (Test 1 and Test 2),
a standalone forward problem (an extension of the published methodology), and a convergence and
identifiability analysis. All data are synthetic and noise-free.

Detailed reports are in `docs/audit/`. Provenance of the published result files is in
`docs/REDACTIONS.md` and `results/SHA256SUMS`.

## Sources
- Paper and S4 Text: Yazdani, Lu, Raissi, Karniadakis, PLoS Comput Biol 16(11): e1007575 (2020).
  The PDFs are not redistributed in this repository.
- Authors' public code: `lu-group/sbinn` at commit `2d2639a` (Apache-2.0), files
  `sbinn/data_generation.py` and `sbinn/sbinn_tf.py`. It accompanies a 2023 book chapter
  (Daneker et al., Methods Mol Biol 2634: 87-105) and is not verified to be the code used for the
  2020 paper. It was used for nominal values ($U_m = 90$), units (states are amounts in mU and mg;
  meals in mg), search ranges and the training schedule. No code was copied from it.

## Design decisions
| Item | Choice | Reason |
|---|---|---|
| Framework | Own PyTorch implementation (no DeepXDE) | Full control and transparency |
| Derivatives | Forward-mode `torch.func.jvp`, one pass for all 6 outputs | About 6x cheaper than 6 reverse passes; tested against autograd |
| Network | features $[\tilde t,\sin(\tilde t),\ldots,\sin(5\tilde t)]$ with $\tilde t=0.01t$; 3 x 128 swish | Paper Tables 1 and 2, reference code |
| Inverse output transform | Hard constraint at T0 = 0 and T1 = 1799 (full state) | Paper's auxiliary loss (Eq. 6), as in the reference code |
| Forward output transform | $\mathbf{x}(0)+\tanh(t/10)\boldsymbol{\gamma}\odot\mathbf N(t)$; only $x(0)$ imposed | A forward problem must not use x(T1) |
| Loss weights | ODE [1, 1, $10^{-2}$, 1, 1, 1], data $10^{-2}$ | Reference code |
| Schedule | 10k data-only steps, then 600k joint Adam steps, lr $10^{-3}$ | Paper Table 1 lists 2,000 + 600,000; reference code uses 10,000 + up to 1,000,000 |
| Observations | 360 random G samples plus both endpoints, t in [0, 1799] | Paper Fig 7, reference code |

## Initialisation finding
The reference code initialises every raw parameter at 0, the centre of its search range. Because
the ranges are centred on the truth, 15 of 17 Test 1 parameters start at the ground truth to
float32 precision in the reference code (k 0.40% off, $t_d$ 4.17% off), and 16 of 17 in this
project's `center` mode (k bounds built from 1/120). Centred runs therefore test stability at the
answer, not recovery; random initialisation (uniform in the inner 80% of each range) is the main
test. Details: `docs/audit/PARAMETER_INITIALIZATION_AUDIT.md`.

## Run history
- **First launch (2026-11-16).** `forward_ic` (200k iterations, learning rate halved every 50k)
  finished in 43 min. The first inverse runs (`inv_t1_center`, `inv_t1_random_s0`) were lost to
  machine reboots at 550k and 380k iterations; their partial logs are kept in `results/inv_*` as
  historical records. Checkpoints were then only written at the end of a run.
- **Fault tolerance.** Atomic, SHA-256-verified checkpoints every 5,000 iterations, validated as
  bitwise identical to uninterrupted training (`docs/audit/CHECKPOINT_RECOVERY_VALIDATION.md`).
- **Inverse experiments A to D (2026-11-17).** Locked protocol
  (`docs/audit/INVERSE_EXPERIMENT_PROTOCOL.md`), launched with `scripts/launch_m3.sh`, 610,000
  optimiser steps each. The restarted runs A and B reproduce every printed value of the
  interrupted logs (58 and 41 lines).
- **Controlled extension of run B (2026-11-17/18).** 600k to 700k to 800k stage-2 iterations
  with `scripts/launch_m4_extension.sh`, under a convergence criterion fixed before the extension.

## Milestone 1: audit (2026-11-16)
Documents: `docs/audit/MILESTONE_1_AUDIT.md`, `docs/audit/REFERENCE_COMPARISON.md`,
`docs/audit/PARAMETER_INITIALIZATION_AUDIT.md`. Reference pinned at
`lu-group/sbinn@2d2639a83e799fed32ee0a2d805ac5e87e38915e`.
- Model, residual and derivatives verified (simulator vs the authors' data generator within
  $1.0\times 10^{-7}$ relative).
- No critical findings. High: the inverse runs also use the full true state at $t = 0$ and
  $t = 1799$; the centred run is replication-only; the initialisation wording above was corrected.
- Medium items addressed in the locked protocol: k bounds (1/120 vs 0.0083), the 10k + 600k
  schedule, Test 2 volume bounds (an assumption), evaluation beyond the training grid.

## Milestone 2: forward validation (2026-11-17)
Documents: `docs/audit/MILESTONE_2_FORWARD_VALIDATION.md`,
`docs/audit/FORWARD_NUMERICAL_REFERENCE.md`, `docs/audit/FORWARD_REPRODUCIBILITY.md`.
Data and figures: `results/validation/forward/`.
- Reference: DOP853 at rtol $10^{-13}$ with restarts at meals; a Radau cross-check agrees to within
  $4.8\times 10^{-12}$.
- Forward SBINN: initial condition exact by construction; relative $L^2$ at 18,191 unseen interior
  times $8.7\times 10^{-5}$ ($I_i$) to $1.8\times 10^{-4}$ ($I_p$), G $1.3\times 10^{-4}$, equal to the collocation-point errors. Largest
  error: G, 79 mg at the meal kink $t = 300$. Unseen times are interpolation inside [0, 1799];
  beyond 1799 the forward network fails (17% to 55%).
- Residuals away from meals: 0.07% to 0.21% of the RMS right-hand side.
- Determinism replay bitwise equal for 2,000 iterations.

## Milestone 3: inverse reproduction (2026-11-17)
Report: `docs/audit/MILESTONE_3_INVERSE_REPRODUCTION.md`; data: `results/validation/inverse/`.
- Runs: A (Test 1, centred), B (Test 1, random, seed 0), C (Test 1, random, seed 1),
  D (Test 2, random, seed 0); training time 13,112 to 13,686 s each on CPU.
- Median parameter error at 600k: A 3.1% (started at the truth), B 4.4%, C 6.4%, D 8.6%
  (paper Test 1: 5.2%). $C_2$ converges to about 35 ($`-76\%`$) in every run; $t_p$ at its upper bound in C
  and D.
- **The 600k values are not converged**: parameters were still moving toward the truth.
- Latent-state relative $L^2$ $1.0\times 10^{-2}$ to $1.3\times 10^{-1}$; glucose $1.5\times 10^{-4}$ to $2.0\times 10^{-4}$. Forecast from the known
  $x(1799)$ with inferred parameters: G relative $L^2$ after the unseen 2000-min meal 0.35% (A) to
  1.3% (D).

## Milestone 4: convergence and identifiability (2026-11-17 to 2026-11-21)
Report: `docs/audit/MILESTONE_4_IDENTIFIABILITY.md`; details in
`docs/audit/CONVERGENCE_ANALYSIS.md`, `docs/audit/PARAMETER_SENSITIVITY.md`,
`docs/audit/PROFILE_ANALYSIS.md`; data and figures in `results/validation/identifiability/`.
- Convergence: at 600k no run had converged (parameter drift 5.8% to 12.5% per 50k iterations)
  although the loss looked stable. Criterion fixed in advance: maximum parameter drift at most 1%
  per 50k, and loss trends not distinguishable from zero.
- Extension of **run B only** (600k to 700k to 800k): criterion met at 800k; median parameter
  error 4.4% to 0.7%; **16 of 17 parameters within 2.8%**; latent states 4.8 times better;
  glucose forecast 6 times better. **$C_2$ unchanged at 34.65 ($`-76\%`$).**
- Sensitivity (complex step, log coordinates): full numerical rank 17 at the truth (tolerance
  $10^{-6}$ of the largest singular value), condition number $2.5\times 10^{4}$; the weakest direction is the $C_2$
  axis (norm 39 times below the next parameter); the second is ($C_4$, $U_0$, $C_5$, $R_m$, $t_i$). Imposing
  $x(1799)$ exactly fixes 6 combinations but not C2.
- $C_2$: $f_2$ is saturated (at least 99.68% of $U_b$ at the truth); the profile is flat at 0.16 mg
  glucose RMSE for $C_2$ up to about 72, with a unique minimum at 144. Classified as a practical
  (weak) identifiability limitation under this design, not proven structural.
- $t_p$: sharp unique profile minimum at the truth; its 600k error was an optimisation limitation.
- Environment: results reproduced bitwise in an isolated virtual environment built from
  `uv.lock` (replays, resume and checkpoint predictions).

## Limitations
- Synthetic, noise-free observations only.
- The inverse problems know the full six-dimensional state at $t = 0$ and $t = 1799$.
- Only run B was extended; runs A, C, D and Test 2 remain unconverged at 600k; one seed per
  configuration.
- Local sensitivity analysis and two coarse profiles; 27 of 34 terminal-state profile fits hit
  the evaluation cap (upper bounds).
- The 600k protocol is a documented reproduction variant, not an exact reproduction of the 2020
  runs.
- Training checkpoints (`runs/`) and the reference PDFs are not part of this repository, so the
  evaluation, extension and profile scripts cannot be re-run without retraining.

## Repository history note
The Git history was rewritten once before publication (`docs/REDACTIONS.md`). Commit hashes
quoted in `docs/audit/` and in `results/` refer to the original local history:
`cb047fc` is now `ea897bc`, and `8babcb8` is now `daf19e9`.

## Test suite
40 tests, deterministic, CPU only, no network access: `uv run pytest -q`.
