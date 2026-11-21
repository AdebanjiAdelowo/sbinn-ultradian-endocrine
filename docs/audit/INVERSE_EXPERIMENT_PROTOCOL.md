# Inverse experiment protocol (locked 2026-11-17, before launch)

Sources compared: paper P (Yazdani et al. 2020, main text and Table 1, 2, 5), S4 Text,
reference code R (`lu-group/sbinn@2d2639a`, the 2023 book-chapter code; **not known to be the
code used for the 2020 paper**), and this implementation O (`src/sbinn_ultradian/sbinn.py`,
arithmetic bitwise identical to commit `cb047fc`, see CHECKPOINT_RECOVERY_VALIDATION.md).
Details of each comparison: REFERENCE_COMPARISON.md (Milestone 1).

**Status of the configuration as a whole: a documented reproduction variant.** It follows R
wherever R is explicit, and it is not an exact reproduction of the 2020 runs, which cannot be
established from the available material (S3 Table was never obtained).

## 1. Settings

| Setting | P / S4 | R | Locked choice (O) | Label |
|---|---|---|---|---|
| ODE, $f_1$ to $f_4$, $I_G(t)$, units | S4 | identical | identical (verified to $10^{-7}$ vs R's generator) | matches R and S4 |
| Nominal (true) values | Table 5 | `data_generation.py` ($k = 1/120$, $U_m = 90$, $C_3 = 100$) | same | matches R |
| Training window | 0 to 1800 min | $t=0,1,\ldots,1799$ | $t=0,1,\ldots,1799$ | matches R |
| Collocation points | equispaced | 1,800 integer times | same | matches R |
| Glucose observations | 360 (Fig 7) or 600 (Fig 8 caption) | 360 random interior + 2 end points, unseeded | 360 random interior (seed `data_seed = 0`) + 2 end points = 362, noise-free | matches R (seeded); P is internally inconsistent |
| Known initial state $x(0)$ | Eq. 6 (all states) | hard constraint | hard constraint | matches R |
| Known terminal state $x(1799)$ | Eq. 6, "final time instant" (all states) | hard constraint | hard constraint | matches R; **all six states at $t = 1799$ are given** |
| Network | Table 1 "depth 4, width 128", swish | 3 hidden layers × 128, swish, Glorot normal | $3 \times 128$, SiLU, `xavier_normal_` (untruncated), zero bias | matches R; P's "depth 4" read as 4 weight layers (unresolved) |
| Features | $\tilde t$, $\sin(\ell\tilde t)$ for $\ell=1,\ldots,5$ | $\tilde t=0.01t$ | same | matches R |
| Output transform / scaling | scale by mean magnitudes | linear endpoint interpolation plus $\tanh(t)\tanh(1799-t)[1,1,100,1,1,1]\odot\mathbf N(t)$ | same | matches R |
| Loss weights | balanced manually | ODE [1, 1, 0.01, 1, 1, 1], data 0.01 | same | matches R |
| Optimiser | Adam, lr $10^{-3}$, full batch | same, constant lr | same | matches R |
| Stage 1 (data only, network only) | 2,000 iterations (Table 1) | 10,000 | **10,000** | matches R, not P |
| Stage 2 (all losses, network + parameters, new Adam) | 600,000 (Table 1) | 1,000,000 | **600,000** | matches P, not R: **reproduction variant** |
| Test 1 inferred set | 17 (Table 5) | 17 | same 17 | matches |
| Fixed parameters, Test 1 | $V_p$, $V_i$, $V_g$ (and $C_3$) | $V_p$ 3, $V_i$ 11, $V_g$ 10, $C_3$ 100 | same | matches |
| Bounds E, $t_p$, $t_i$, $t_d$ | "seven parameters from [38]" | [0.1, 0.3], [4, 8], [60, 140], [25/3, 50/3] | same | matches R; P's other three literature ranges unknown |
| Bound k | (0.2x, 1.8x) | built from 0.0083: [0.00166, 0.01494] | **built from 1/120: [0.0016667, 0.015]** | **reproduction variant** (0.4% shift; kept unchanged from the interrupted runs so A and B restart them exactly) |
| Other 12 bounds | (0.2x, 1.8x) | same | same | matches R |
| Test 2 inferred set | 20 (Table 5) | **no Test 2 code** | Test 1 plus $V_p$, $V_i$, $V_g$ | follows P |
| Test 2 volume bounds | not stated (S3) | — | **(0.2x, 1.8x)**: [0.6, 5.4], [2.2, 19.8], [2, 18] | **assumption** |
| Initialisation, centred | not described | raw 0 (range centre) | raw value $0$, with 16 of 17 exactly at truth, $t_d$ 4.17% off | matches R except k (R: 15 of 17 exact) |
| Initialisation, random | — | — | uniform in inner 80% of each range, `numpy.default_rng(seed)` | O's addition |
| Precision / device | — | float32 (DeepXDE default) | float32, CPU, 4 threads | — |
| Evaluation domain | — | — | training window [0, 1799]; unseen interior times as in Milestone 2; forecast 1799 to 3000 with the 100 g meal at $t = 2000$ | O's protocol |

## 2. The four experiments

All four use the same code, data (`data_seed = 0`), schedule (10,000 + 600,000), weights,
bounds and thread count (4). The only intended differences are listed.

| ID | Run name | Inferred | Init | Seed | Restarts / replaces | Purpose |
|---|---|---|---|---|---|---|
| A | `m3A_t1_center` | Test 1 (17) | centred | 0 | `inv_t1_center` (interrupted at 550k/600k) | replication benchmark of the reference-style set-up; **not** evidence of recovery from unknown values |
| B | `m3B_t1_random_s0` | Test 1 (17) | random | 0 | `inv_t1_random_s0` (interrupted at 380k/600k) | joint reconstruction and estimation from random starts |
| C | `m3C_t1_random_s1` | Test 1 (17) | random | 1 | `inv_t1_random_s1` (planned, never started) | preliminary sensitivity to initialisation |
| D | `m3D_t2_random_s0` | Test 2 (20) | random | 0 | `inv_t2_random_s0` (planned, never started) | volumes also unknown |

Seed semantics: `seed` sets `torch.manual_seed` (network weights) and the
`numpy.default_rng` stream for random initial guesses. With `init = center` the generator is
not used for guesses. Seeds 0 in A and B therefore give identical network initial weights; B and
C differ in both network weights and initial parameter guesses.

Commands (identical to `scripts/lanes.sh` except the run name and the default checkpointing,
which provably does not change the arithmetic):

```
PYTHONPATH=src nice -n 10 .venv/bin/python scripts/run_experiment.py --name m3A_t1_center    --problem inverse --params test1 --init center --iters 600000
PYTHONPATH=src nice -n 10 .venv/bin/python scripts/run_experiment.py --name m3B_t1_random_s0 --problem inverse --params test1 --init random --seed 0 --iters 600000
PYTHONPATH=src nice -n 10 .venv/bin/python scripts/run_experiment.py --name m3C_t1_random_s1 --problem inverse --params test1 --init random --seed 1 --iters 600000
PYTHONPATH=src nice -n 10 .venv/bin/python scripts/run_experiment.py --name m3D_t2_random_s0 --problem inverse --params test2 --init random --seed 0 --iters 600000
```

Defaults in force: `--stage1 10000 --n-obs 360 --noise 0 --data-seed 0 --lr 1e-3
--lr-decay-every 0 --threads 4 --log-every 1000 --ckpt-every-iters 5000 --ckpt-every-seconds 300`.
Checkpoints: `runs/<name>/checkpoints/`; results: `results/<name>/`. If interrupted, the same
command resumes from the latest valid checkpoint.

The interrupted logs `results/inv_t1_center/train.log` and `results/inv_t1_random_s0/train.log`
are kept unchanged as historical records. They are not used to reconstruct any state. Because A
and B use the same configuration, code arithmetic and thread count, their logs are expected to
match the interrupted logs at every printed value, which is checked after the runs.

## 3. Pre-registered evaluation (fixed before any result)

* Parameters: initial, final, absolute and relative error vs truth; "near a bound" if within 2%
  of the range width of either bound; comparison of final vs initial relative error.
* States on the training window: relative $L^2$, RMSE, NRMSE (range of the reference over
  [0, 1799]), MAE, max AE, on collocation times, unseen interior times, near-meal unseen times;
  observed G separated from latent $I_p$, $I_i$, $h_1$, $h_2$, $h_3$.
* Glucose fit: RMSE at the 362 observation times.
* Constraint errors at $t = 0$ and $t = 1799$ (expected zero up to float32 round-off: hard constraint).
* ODE residuals with the **inferred** parameters at unseen times (physical units, meal-jump
  window $\lvert t-t_j\rvert\le 1$ min reported separately).
* Forecast (physics-based): integrate Eq. (S6) with the inferred parameters (DOP853,
  rtol $10^{-12}$, restart at meals) from the **known terminal state $x(1799)$**, with the prescribed
  meal input (all four meals, including the decaying tails of the three training meals and the
  100 g meal at $t = 2000$, using the inferred k), over 1799 to 3000 min. Truth: the same equations
  with true parameters from the same $x(1799)$. Errors reported for $1799 < t < 2000$ (before the
  future meal) and $2000 \le t \le 3000$ (after). No observation after $t = 1799$ is used.
* Secondary: whole-trajectory re-simulation from $x(0)$ with the inferred parameters on 0 to 3000
  (shows how parameter errors propagate inside the training window).
* Neural-network extrapolation beyond $t = 1799$ is not used for forecasting.
