# Milestone 3: inverse problem reproduction

Dates: 2026-11-17 00:30 to 20:45 CET. Protocol: INVERSE_EXPERIMENT_PROTOCOL.md (locked before
launch). Fault tolerance: CHECKPOINT_RECOVERY_VALIDATION.md. Data:
`results/validation/inverse/` (`parameter_comparison.csv`, `state_metrics.csv`,
`forecast_metrics.csv`, `residual_metrics.csv`, `run_summary.csv`, `late_drift.csv`,
`analysis.json`, `interrupted_log_match.json`, `figures/`).

Reproduce the evaluation (about 15 s each):
`PYTHONPATH=src .venv/bin/python scripts/evaluate_inverse.py`, then
`scripts/inverse_analysis.py` and `scripts/compare_interrupted_logs.py`.

**What the network is given (all four runs):** 362 noise-free glucose values (360 random interior
times plus $t = 0$ and $t = 1799$ min), **the full true state at $t = 0$ and at $t = 1799$ min** (hard
constraints, as in the reference code), the meal times and amounts, and the ODE form with the
non-inferred parameters at nominal values. $I_p$, $I_i$, $h_1$, $h_2$, $h_3$ are never observed in the interior.

## 1. Environment repair

| Step | Result |
|---|---|
| Location | the 3 `.pth` files are inside `.venv/lib/python3.12/site-packages` of this project (verified with `realpath`) |
| Flags before | `hidden` on all 3 |
| `chflags nohidden` on those 3 files | applied; `import sbinn_ultradian` worked immediately without `PYTHONPATH`; interpreter `sys.prefix` = project `.venv`; torch 2.15.0, numpy 2.5.5, scipy 1.18.1 from the project `site-packages` |
| Persistence | **failed**: the flag was back within 15 s with no project process running; `.venv` and every entry in it carry `hidden`. Suspected iCloud file provider for `~/Documents` (not proven; identifying the process needs `sudo fs_usage`). As instructed, no broader change was attempted. |
| Workaround | explicit `PYTHONPATH=src` (all commands in this milestone); `scripts/*.py` also insert `src` themselves |
| Base env | unchanged before and after: numpy 1.26.4, torch 2.11.0, scipy 1.13.1, matplotlib 3.8.4, pandas 2.2.2, no `sbinn` package |
| Tests | 33 passed (22 earlier + 11 checkpoint tests) |

## 2. Checkpointing and recovery (summary)

Atomic, SHA-256-verified, fingerprinted checkpoints every 5,000 iterations or 300 s, at the
stage transition and at completion; retention of the newest 3 periodic files only within each
run's own `checkpoints/` directory. Recovery was **bitwise identical** to uninterrupted training for
network-only (stage 1), joint, across the stage transition, after SIGKILL of a separate process,
after corruption of the newest checkpoint, and for Test 2; the new trainer is bitwise identical
to the original trainer of commit `cb047fc`. All four production runs completed in a single
session each (no resume was needed), with 3 periodic + stage-transition + final checkpoints left
per run.

**The restarted runs reproduce the interrupted runs exactly.** Every printed value (data loss,
six ODE losses, six parameters) in the historical logs equals the new logs: A vs
`inv_t1_center` at 58 lines (up to stage 2 iteration 550,000), B vs `inv_t1_random_s0` at 41 lines
(up to 380,000) (`interrupted_log_match.json`). The historical logs were only read.

## 3. Experiments and resources

| ID | Run | Inferred | Init | Training time | Sessions | Optimiser steps |
|---|---|---|---|---|---|---|
| A | `m3A_t1_center` | 17 | centred (16 of 17 start exactly at truth) | 13,146 s | 1 | 610,000 |
| B | `m3B_t1_random_s0` | 17 | random, seed 0 | 13,348 s | 1 | 610,000 |
| C | `m3C_t1_random_s1` | 17 | random, seed 1 | 13,686 s | 1 | 610,000 |
| D | `m3D_t2_random_s0` | 20 | random, seed 0 | 13,112 s | 1 | 610,000 |

Launched 13:06, four concurrent processes at 4 threads and `nice 10` (chosen from the measured
aggregate throughput: 70, 127, 162, 214 it/s for 1 to 4 concurrent runs). Training time excludes
system sleep (monotonic clock); B and C finished at 17:28 and 18:18 because the machine slept for
part of the afternoon. Total training time 53,292 s (14.8 process-hours, about 1 to 1.1 cores each
by `ps`), peak memory about 250 MB per run, disk 2.8 MB checkpoints + 0.5 MB results per run,
3.5 MB of evaluation output. Other CPU use in this milestone: recovery check 100 s, benchmark
about 1 min, evaluation and analysis under 1 min.

## 4. Parameter recovery

Relative error $\lvert\hat p-p\rvert/p$. Bounds as in the protocol; `*` = within 2% of the range width from a
bound. Paper = Table 5 ($U_0$, $U_m$ from U0/C3, Um/C3 with $C_3 = 100$).

| Param | Truth | A init → final (err) | B init → final (err) | C init → final (err) | D init → final (err) | Paper T1 (err) | Paper T2 (err) |
|---|---|---|---|---|---|---|---|
| E | 0.2 | $0.2 \to 0.2074$ (3.7%) | $0.222 \to 0.211$ (5.5%) | $0.202 \to 0.2315$ (15.7%) | $0.123 \to 0.2256$ (12.8%) | 0.209 (4.5%) | 0.216 (8.0%) |
| $t_p$ | 6 | $6 \to 6.484$ (8.1%) | $5.26 \to 6.713$ (11.9%) | $7.44 \to 7.996$* (33.3%) | $7.00 \to 7.994$* (33.2%) | 6.58 (9.7%) | 6.30 (5.0%) |
| $t_i$ | 100 | $100 \to 96.81$ (3.2%) | $70.6 \to 95.29$ (4.7%) | $77.2 \to 87.24$ (12.8%) | $126.4 \to 119.3$ (19.3%) | 96.6 (3.4%) | 136 (36%) |
| $t_d$ | 12 | $12.5 \to 11.83$ (1.4%) | $9.28 \to 11.75$ (2.1%) | $15.5 \to 11.28$ (6.0%) | $13.2 \to 10.89$ (9.2%) | 11.8 (1.7%) | 11.6 (3.3%) |
| k | 0.008333 | exact → 0.008349 (0.2%) | $0.0117 \to 0.008357$ (0.3%) | $0.0063 \to 0.00837$ (0.4%) | $0.0108 \to 0.008358$ (0.3%) | 0.00837 (0.4%) | 0.00833 (0.04%) |
| $R_m$ | 209 | $209 \to 215.3$ (3.0%) | $319 \to 219.8$ (5.2%) | $189 \to 222.5$ (6.4%) | $221 \to 197.3$ (5.6%) | 232 (11.0%) | 198 (5.3%) |
| $a_1$ | 6.6 | $6.6 \to 6.598$ (0.03%) | $7.50 \to 6.606$ (0.1%) | $9.37 \to 6.669$ (1.0%) | $10.3 \to 6.505$ (1.4%) | 6.56 (0.6%) | 6.48 (1.8%) |
| $C_1$ | 300 | $300 \to 308.6$ (2.9%) | $388 \to 312.5$ (4.2%) | $265 \to 320.7$ (6.9%) | $421 \to 350.8$ (16.9%) | 321 (7.0%) | 277 (7.7%) |
| $C_2$ | 144 | $144 \to 34.90$ (75.8%) | $152 \to 34.73$ (75.9%) | $153 \to 34.78$ (75.8%) | $52.3 \to 35.66$ (75.2%) | 52.6 (63.5%) | 44.9 (68.8%) |
| $C_4$ | 80 | $80 \to 73.56$ (8.1%) | $125 \to 71.66$ (10.4%) | $31.6 \to 69.61$ (13.0%) | $117 \to 76.48$ (4.4%) | 67.1 (16.1%) | 73.9 (7.6%) |
| $C_5$ | 26 | $26 \to 25.69$ (1.2%) | $36.5 \to 25.57$ (1.7%) | $34.4 \to 25.33$ (2.6%) | $10.5 \to 28.08$ (8.0%) | 25.2 (3.1%) | 25.6 (1.5%) |
| $U_b$ | 72 | $72 \to 69.57$ (3.4%) | $26.2 \to 68.85$ (4.4%) | $75.5 \to 67.57$ (6.2%) | $93.2 \to 72.79$ (1.1%) | 68.3 (5.1%) | 73.6 (2.2%) |
| $U_0$ | 4 | $4 \to 4.332$ (8.3%) | $5.83 \to 4.423$ (10.6%) | $3.13 \to 4.581$ (14.5%) | $2.34 \to 4.140$ (3.5%) | 4.64 (16%) | 4.63 (15.8%) |
| $U_m$ | 90 | $90 \to 83.63$ (7.1%) | $36.3 \to 81.83$ (9.1%) | $123 \to 79.19$ (12.0%) | $132 \to 75.99$ (15.6%) | 79.0 (12.2%) | 97.5 (8.3%) |
| $R_g$ | 180 | $180 \to 180.5$ (0.3%) | $233 \to 180.8$ (0.4%) | $135 \to 181.8$ (1.0%) | $190 \to 184.8$ (2.7%) | 182 (1.1%) | 182 (1.1%) |
| $\alpha$ | 7.5 | $7.5 \to 7.665$ (2.2%) | $4.39 \to 7.736$ (3.2%) | $7.05 \to 7.936$ (5.8%) | $5.58 \to 8.340$ (11.2%) | 7.89 (5.2%) | 7.94 (5.9%) |
| $\beta$ | 1.772 | $1.772 \to 1.826$ (3.1%) | $2.60 \to 1.841$ (3.9%) | $0.94 \to 1.842$ (4.0%) | $1.60 \to 1.893$ (6.8%) | 1.91 (7.8%) | 1.85 (4.4%) |
| $V_p$ | 3 | — | — | — | $3.53 \to 2.659$ (11.4%) | — | 2.97 (1.0%) |
| $V_i$ | 11 | — | — | — | $7.76 \to 8.233$ (25.2%) | — | 9.25 (15.9%) |
| $V_g$ | 10 | — | — | — | $4.12 \to 9.397$ (6.0%) | — | 11.3 (13%) |

Summary (`run_summary.csv`):

| | A | B | C | D | Paper T1 |
|---|---|---|---|---|---|
| Median initial error | 0% | 40.1% | 24.0% | 29.4% | not reported |
| Median final error | 3.1% | 4.4% | 6.4% | 8.6% | 5.2% (Test 1 set) |
| Parameters within 10% | 16 of 17 | 13 of 17 | 10 of 17 | 11 of 20 | 12 of 17 |
| Near a bound | none | none | $t_p$ (upper) | $t_p$ (upper) | n/a |

Notes: (1) In the paper k is printed as 0.0083 nominal; against the data value 1/120 its
reported 0.00837 is 0.4% off. (2) $C_2$ in all runs ends at 34.7 to 35.7, which is 2.7% of the range
width above its lower bound 28.8 (outside the 2% flag, but close).

**Parameter accuracy vs initialisation.** B and C reduced the median error from 40% to 4.4% and
from 24% to 6.4%. A, which started 16 of 17 parameters exactly at the truth, ended with a median
error of 3.1%: **training moved every parameter away from its true starting value**, including
$C_2$ by $`-76\%`$. A is therefore not evidence of recovery; it shows that the true parameter vector is
not a stationary point of this training problem.

## 5. State reconstruction (training window [0, 1799])

Relative $L^2$ on unseen interior times (18,191 non-collocation times, interpolation, not
extrapolation). G is the observed state; the other five are latent.

| Exp | G (observed) | $I_p$ | $I_i$ | $h_1$ | $h_2$ | $h_3$ | max NRMSE |
|---|---|---|---|---|---|---|---|
| A | $1.6\times 10^{-4}$ | $2.6\times 10^{-2}$ | $1.0\times 10^{-2}$ | $2.1\times 10^{-2}$ | $1.8\times 10^{-2}$ | $1.6\times 10^{-2}$ | $6.5\times 10^{-3}$ |
| B | $1.5\times 10^{-4}$ | $3.7\times 10^{-2}$ | $1.3\times 10^{-2}$ | $2.9\times 10^{-2}$ | $2.4\times 10^{-2}$ | $2.1\times 10^{-2}$ | $9.2\times 10^{-3}$ |
| C | $2.0\times 10^{-4}$ | $7.5\times 10^{-2}$ | $1.7\times 10^{-2}$ | $5.4\times 10^{-2}$ | $4.1\times 10^{-2}$ | $3.3\times 10^{-2}$ | $1.8\times 10^{-2}$ |
| D | $1.8\times 10^{-4}$ | $1.3\times 10^{-1}$ | $4.5\times 10^{-2}$ | $1.0\times 10^{-1}$ | $8.3\times 10^{-2}$ | $7.1\times 10^{-2}$ | $3.3\times 10^{-2}$ |

* Latent errors on unseen times equal those on collocation times (all states, all runs, to two
  digits): there is no interpolation penalty; the latent error is systematic, consistent with the
  latent trajectories following the inferred (not the true) parameters.
* Near meals ($[t_j-30,t_j+60]$) latent errors are 1.1 to 1.3 times the overall value; away
  from meals 0.6 to 0.9 times.
* Glucose fit at the 362 observation times: RMSE 1.20 (A), 0.70 (B), 0.68 (C), 0.42 (D) mg, on
  $G \approx 8,300$ to 18,800 mg (relative $10^{-4}$ or below).
* Constraint errors: $\lvert\hat x(0)-x(0)\rvert=0$ exactly; $\max\lvert\hat x(1799)-x(1799)\rvert=2.4\times 10^{-4}$ (float32 round-off
  of the hard constraint), identical in all runs.
* ODE residuals with the **inferred** parameters, unseen times more than 1 min from a meal:
  normalised RMS (RMS r / RMS of the true right-hand side) $2.2\times 10^{-3}$ to $1.3\times 10^{-2}$, largest for $h_3$ in D
  (`residual_metrics.csv`). The networks satisfy their own (inferred) equations well; latent errors
  come from parameter error, not from residual.

## 6. Forecasting with inferred parameters (physics-based)

The ODE (DOP853, rtol $10^{-13}$, restart at meals) is integrated with each run's inferred parameters
**from the known true state $x(1799)$** with the prescribed future input (decaying tails of the three
training meals plus a 100 g meal at $t = 2000$, all with the inferred k). Truth: the same equations
with true parameters from the same $x(1799)$. No observation after $t = 1799$ is used. The neural
network itself is not used for $t > 1799$.

Relative $L^2$ per window (`forecast_metrics.csv`):

| Exp | Window | $I_p$ | $I_i$ | G | $h_1$ | $h_2$ | $h_3$ |
|---|---|---|---|---|---|---|---|
| A | $1799 < t < 2000$ (before meal) | $7.1\times 10^{-4}$ | $6.2\times 10^{-4}$ | $2.0\times 10^{-4}$ | $6.9\times 10^{-4}$ | $6.7\times 10^{-4}$ | $6.4\times 10^{-4}$ |
| A | $2000 \le t \le 3000$ (after meal) | $1.8\times 10^{-2}$ | $8.1\times 10^{-3}$ | $3.5\times 10^{-3}$ | $1.3\times 10^{-2}$ | $9.9\times 10^{-3}$ | $8.4\times 10^{-3}$ |
| B | before | $1.3\times 10^{-3}$ | $4.8\times 10^{-4}$ | $3.1\times 10^{-4}$ | $1.2\times 10^{-3}$ | $1.2\times 10^{-3}$ | $1.2\times 10^{-3}$ |
| B | after | $2.6\times 10^{-2}$ | $1.2\times 10^{-2}$ | $4.9\times 10^{-3}$ | $1.8\times 10^{-2}$ | $1.4\times 10^{-2}$ | $1.2\times 10^{-2}$ |
| C | before | $1.6\times 10^{-3}$ | $1.4\times 10^{-3}$ | $4.2\times 10^{-4}$ | $1.6\times 10^{-3}$ | $1.6\times 10^{-3}$ | $1.5\times 10^{-3}$ |
| C | after | $5.6\times 10^{-2}$ | $2.8\times 10^{-2}$ | $9.2\times 10^{-3}$ | $3.6\times 10^{-2}$ | $2.4\times 10^{-2}$ | $2.0\times 10^{-2}$ |
| D | before | $1.9\times 10^{-3}$ | $2.4\times 10^{-4}$ | $4.9\times 10^{-4}$ | $1.8\times 10^{-3}$ | $1.8\times 10^{-3}$ | $1.7\times 10^{-3}$ |
| D | after | $1.4\times 10^{-1}$ | $4.6\times 10^{-2}$ | $1.3\times 10^{-2}$ | $1.0\times 10^{-1}$ | $8.4\times 10^{-2}$ | $7.2\times 10^{-2}$ |

Maximum glucose error after the meal: 122 (A), 171 (B), 341 (C), 517 (D) mg, at a peak of about
22,400 mg. Before the meal the state starts at the true $x(1799)$ and stays close to it, so those
errors are small by construction of the protocol.

Secondary (whole-trajectory re-simulation from $x(0)$ with inferred parameters, 0 to 1799): G
relative $L^2$ $7.0\times 10^{-4}$ (A), $1.0\times 10^{-3}$ (B), $2.4\times 10^{-3}$ (C), $3.5\times 10^{-3}$ (D); latent states up to $2.6\times 10^{-2}$ (A) to
$1.3\times 10^{-1}$ (D), matching the network's latent errors in §5.

## 7. Published vs reproduced

| Aspect | Paper (Table 5, Fig 8) | This study |
|---|---|---|
| Test 1 median parameter error | 5.2% (from Table 5) | 3.1% (A, centred), 4.4% (B), 6.4% (C) |
| Test 1 worst parameter | $C_2$, 63.5% low | $C_2$, 75.8% low in every run |
| Test 2 | volumes 1.0%, 15.9%, 13% off; $t_i$ 36% | volumes 11.4%, 25.2%, 6.0%; $t_i$ 19.3% (one seed) |
| Forecast after a 100 g meal | "high accuracy" (figure only) | G relative $L^2$ 0.35% to 1.3% |

Qualitatively the reproduction agrees with the paper: glucose is fitted essentially exactly,
most parameters land within about 10%, $C_2$ is strongly underestimated, Test 2 is worse than
Test 1, and forecasting with inferred parameters is accurate for glucose. Quantitative equality is
not expected: the protocol is a reproduction variant (schedule, k bounds, centring rules, Test 2
bounds), the paper's initialisation is undocumented, and the paper reports one run per test.

## 8. Preliminary interpretation (not an identifiability analysis)

1. **Training is not converged at 600,000 stage-2 iterations.** Over the last 100k iterations the
   largest parameter change was 18% to 20% of the true value in every run, and 16 of 17 (A, B),
   14 of 17 (C) and 16 of 20 (D) parameters were still moving toward the truth
   (`late_drift.csv`). The reported values are therefore snapshots along a path, not optima. The
   historical runs illustrate this: at iteration 390,000, run A had $t_p = 8.0$ (bound), $E = 0.231$,
   $t_i = 87$; by 600,000 these were 6.48, 0.207 and 96.8.
2. **Common path, different progress, not different optima (so far).** After about 20k
   iterations the four runs follow nearly the same parameter path (fig4): E rises to about 1.15×
   truth, $t_p$ sits at its upper bound for about 400k iterations, $R_m$ and $C_1$ overshoot then return.
   A and B left the $t_p$ bound around 450k to 550k iterations; C and D had not by 600k. With
   evidence from two random seeds this cannot be generalised, and whether C would reach the same
   end point with more iterations was not tested.
3. **Similar trajectories from different parameter combinations.** C's parameters
   ($t_p$ +33%, E +16%, $t_i$ $`-13\%`$) and B's ($t_p$ +12%, E +5.5%, $t_i$ $`-4.7\%`$) give nearly the same glucose: G
   re-simulation errors $2.4\times 10^{-3}$ and $1.0\times 10^{-3}$, glucose RMSE at observations 0.68 and 0.70 mg. The
   glucose data alone discriminate weakly between them; the latent insulin states differ more
   ($I_p$ $7.5\times 10^{-2}$ vs $3.7\times 10^{-2}$).
4. **$C_2$ has almost no effect on the trajectories in this regime.** With the true trajectory,
   $G/(C_2 V_g)$ $\ge 5.75$, so $f_2=U_b(1-e^{-G/(C_2 V_g)})$ is saturated near Ub. Replacing only $C_2$ by the
   converged 35.0 (all else true) changes $f_2$ by at most 0.23 mg/min (0.32% of $U_b$) and the
   trajectories by at most $5.4\times 10^{-4}$ relative $L^2$ (G $2.7\times 10^{-4}$), comparable to the network's own glucose
   reconstruction error. The consistent drift to about 35 in all four runs, including A, which
   started at 144, is therefore driven by small loss trade-offs, not by the data. This is a
   sensitivity observation; formal practical identifiability is deferred to Milestone 4.
5. **Test 1 vs Test 2.** Adding the three volumes (D) leaves glucose fit as good (0.42 mg RMSE)
   but latent errors are about 3.6 times those of B, the Test 1 run with the same seed ($I_p$ 13% vs
   3.7%), forecast errors after the meal are 2.6 (G) to 6.1 ($h_2$, $h_3$) times larger, and $V_i$ is off by 25%. One seed per test.
6. **Parameter accuracy vs forecast accuracy.** Over the four runs, the ordering by median
   parameter error (A < B < C < D) equals the ordering by forecast G error after the meal
   (0.35%, 0.49%, 0.92%, 1.26%) and by latent $I_p$ error. Four runs do not establish a relationship;
   the $C_2$ result shows that large errors in insensitive parameters cost little forecast accuracy.

## 9. Figures (`results/validation/inverse/figures/`, PNG and PDF)

| File | Content |
|---|---|
| fig1{A,B,C,D}_states_* | reference vs reconstruction, all six states, glucose observations and known $x(0)$, $x(1799)$ |
| fig2_parameters_initial_true_inferred | initial (hollow), inferred (filled), truth and search range, all runs |
| fig3_parameter_errors | relative error at start (dash) and end (dot) |
| fig4_parameter_evolution | parameter / truth vs stage-2 iteration, all runs |
| fig5_loss_convergence | data loss and weighted ODE loss |
| fig6_centred_vs_random_state_error | pointwise state errors of A, B, C |
| fig7_forecast | physics-based forecasts from $x(1799)$ with the 100 g meal at $t = 2000$ |
| fig8_test1_vs_test2 | parameter and state errors, B vs D |

Existing figures and results of earlier runs were not modified.

## 10. Limitations

1. Training was stopped at a fixed iteration count while parameters were still moving; all
   parameter numbers depend on that choice.
2. Two random seeds for Test 1 and one for Test 2; no robustness conclusion is drawn.
3. The full true state at $t = 0$ and $t = 1799$ is supplied, including the latent states, and the
   forecast starts from the true $x(1799)$; results would differ with glucose-only information.
4. Noise-free synthetic data from the same model; no model-form error.
5. Search ranges are centred on the truth; random starts are drawn from them.
6. Reproduction-variant settings (k bounds built from 1/120, 10k + 600k schedule, Test 2 volume
   bounds, `xavier_normal_` without truncation) are documented in the protocol, not verified against
   the 2020 runs.
