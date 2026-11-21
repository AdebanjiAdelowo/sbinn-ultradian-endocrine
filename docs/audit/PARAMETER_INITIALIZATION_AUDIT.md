# Parameter initialisation audit

Audit date: 2026-11-16. Reference code pinned at `lu-group/sbinn@2d2639a83e799fed32ee0a2d805ac5e87e38915e`.

## Method

* **Reference (R), verified by computation.** Each transform of `sbinn/sbinn_tf.py` (lines 8 to 12
  and 63 to 80) was re-evaluated in float32 at the initial raw value `dde.Variable(0.0)`, i.e.
  $\tanh(0)$ = 0. The DeepXDE TF backend default float is float32. This reproduces the arithmetic of
  the transform; the reference training itself was **not executed**, so the DeepXDE default dtype is
  an assumption (if float64 were used, R's errors below would be exactly 0 where shown $\approx 10^{-8}$).
* **This project (O), verified by computation.** `BoundedParams(TEST1_PARAMS)` was instantiated and
  `values()` read back (float64 raw; the residual casts to float32).
* **Random initial guesses** were reproduced by calling `initial_guess(..., "random",
  np.random.default_rng(seed))`, which is exactly what `train()` does for the queued runs.
* Ground truth = values used to generate the data (`data_generation.py` defaults), including
  $k = 1/120$.
* Tool: `docs/audit/tools/init_audit.py` (run with the project venv and `PYTHONPATH=src`).

## Test 1: centre initialisation, reference vs this project

| Parameter | Ground truth | R lower | R upper | R initial (float32) | R abs err | R rel err | O lower | O upper | O initial (center) | O abs err | O rel err |
|---|---|---|---|---|---|---|---|---|---|---|---|
| E | 0.2 | 0.1 | 0.3 | 0.2 | $2.98\times 10^{-9}$ | $`1.49\times 10^{-6}\%`$ | 0.1 | 0.3 | 0.2 | 0 | 0% |
| $t_p$ | 6 | 4 | 8 | 6 | 0 | 0% | 4 | 8 | 6 | 0 | 0% |
| $t_i$ | 100 | 60 | 140 | 100 | 0 | 0% | 60 | 140 | 100 | 0 | 0% |
| $t_d$ | 12 | 8.33333 | 16.6667 | 12.5 | 0.5 | 4.17% | 8.33333 | 16.6667 | 12.5 | 0.5 | 4.17% |
| k | 0.00833333 | 0.00166 | 0.01494 | 0.0083 | $3.33\times 10^{-5}$ | 0.4% | 0.00166667 | 0.015 | 0.008333333 | 0 | 0% |
| $R_m$ | 209 | 41.8 | 376.2 | 209 | $1.53\times 10^{-5}$ | $`7.3\times 10^{-6}\%`$ | 41.8 | 376.2 | 209 | 0 | 0% |
| $a_1$ | 6.6 | 1.32 | 11.88 | 6.6 | $3.81\times 10^{-7}$ | $`5.78\times 10^{-6}\%`$ | 1.32 | 11.88 | 6.6 | 0 | 0% |
| $C_1$ | 300 | 60 | 540 | 300 | 0 | 0% | 60 | 540 | 300 | 0 | 0% |
| $C_2$ | 144 | 28.8 | 259.2 | 144 | 0 | 0% | 28.8 | 259.2 | 144 | 0 | 0% |
| $C_4$ | 80 | 16 | 144 | 80 | 0 | 0% | 16 | 144 | 80 | 0 | 0% |
| $C_5$ | 26 | 5.2 | 46.8 | 26 | 0 | 0% | 5.2 | 46.8 | 26 | 0 | 0% |
| $U_b$ | 72 | 14.4 | 129.6 | 72 | 0 | 0% | 14.4 | 129.6 | 72 | 0 | 0% |
| $U_0$ | 4 | 0.8 | 7.2 | 4 | $2.38\times 10^{-7}$ | $`5.96\times 10^{-6}\%`$ | 0.8 | 7.2 | 4 | 0 | 0% |
| $U_m$ | 90 | 18 | 162 | 90 | 0 | 0% | 18 | 162 | 90 | 0 | 0% |
| $R_g$ | 180 | 36 | 324 | 180 | 0 | 0% | 36 | 324 | 180 | 0 | 0% |
| alpha | 7.5 | 1.5 | 13.5 | 7.5 | 0 | 0% | 1.5 | 13.5 | 7.5 | 0 | 0% |
| beta | 1.772 | 0.3544 | 3.1896 | 1.772 | $7.44\times 10^{-8}$ | $`4.2\times 10^{-6}\%`$ | 0.3544 | 3.1896 | 1.772 | 0 | 0% |

### Verified conclusions

1. **Reference implementation (R):** 15 of 17 parameters start at the ground truth to float32
   precision (relative error $\le 7.3\times 10^{-8}$, largest for $R_m$). k starts 0.40% off: its bounds are built from 0.0083
   while the data uses 1/120. $t_d$ starts 4.17% off: its range [25/3, 50/3] has centre 12.5. So 16
   of 17 start within 0.4% of the truth.
2. **The earlier statement in `docs/STATUS.md` and in the session report ("for 16 of 17 Test 1
   parameters the centre equals the nominal value" in the reference) is imprecise.** The correct
   statement is "15 of 17 exactly, 16 of 17 within 0.4%". The qualitative conclusion stands: the
   reference run starts at, or next to, the answer.
3. **This project (O), `--init center`:** 16 of 17 start exactly at the truth. Only $t_d$ is off
   (4.17%). O differs from R for k because O builds the k bounds from 1/120 (see
   REFERENCE_COMPARISON.md §3). Consequence: the `inv_t1_center` run is a **replication-only**
   configuration. It cannot be cited as evidence that the method identifies parameters.
4. Every search box, in R and in O, is built around the true value ((0.2x, 1.8x) or literature
   ranges that contain x). Even the random initial guesses are therefore drawn from a box centred on
   the truth. This is a prior that a blind inverse problem would not have.

## Test 1: random initialisation used by queued runs (O)

Uniform in the inner 80% of each range, `default_rng(seed)`.

| Parameter | Truth | seed 0 initial | rel err | seed 1 initial | rel err |
|---|---|---|---|---|---|
| E | 0.2 | 0.22191 | 11% | 0.20189 | 1% |
| $t_p$ | 6 | 5.2633 | 12% | 7.4415 | 24% |
| $t_i$ | 100 | 70.622 | 29% | 77.226 | 23% |
| $t_d$ | 12 | 9.2769 | 23% | 15.491 | 29% |
| k | 0.00833333 | 0.011675 | 40% | 0.0063262 | 24% |
| $R_m$ | 209 | 319.42 | 53% | 188.49 | 10% |
| $a_1$ | 6.6 | 7.5009 | 14% | 9.3684 | 42% |
| $C_1$ | 300 | 388.13 | 29% | 265.13 | 12% |
| $C_2$ | 144 | 152.04 | 6% | 153.14 | 6% |
| $C_4$ | 80 | 124.55 | 56% | 31.622 | 60% |
| $C_5$ | 26 | 36.512 | 40% | 34.437 | 32% |
| $U_b$ | 72 | 26.172 | 64% | 75.515 | 5% |
| $U_0$ | 4 | 5.8299 | 46% | 3.1282 | 22% |
| $U_m$ | 90 | 36.269 | 60% | 123.23 | 37% |
| $R_g$ | 180 | 232.91 | 29% | 134.66 | 25% |
| alpha | 7.5 | 4.3863 | 42% | 7.0536 | 6% |
| beta | 1.772 | 2.5957 | 46% | 0.94195 | 47% |

Median relative distance from truth: seed 0 = 40%, seed 1 = 24%. Closest starts: seed 0, $C_2$ at 6%;
seed 1, E at 1%, $U_b$ at 5%, $C_2$ and alpha at 6%. Recovering those particular parameters in these
runs is weak evidence. By construction no guess lies within 10% of the range width from a bound.

## Test 2: random initialisation, seed 0 (O)

$V_p$, $V_i$, $V_g$ bounds are an **assumption** of O ((0.2x, 1.8x)); R has no Test 2 code and S3 Table was
not obtained.

| Parameter | Truth | O bounds | seed 0 initial | rel err |
|---|---|---|---|---|
| $V_p$ | 3 | [0.6, 5.4] | 3.5259 | 18% |
| $V_i$ | 11 | [2.2, 19.8] | 7.7586 | 29% |
| $V_g$ | 10 | [2, 18] | 4.1245 | 59% |
| E | 0.2 | [0.1, 0.3] | 0.12264 | 39% |
| $t_p$ | 6 | [4, 8] | 7.0025 | 17% |
| $t_i$ | 100 | [60, 140] | 126.42 | 26% |
| $t_d$ | 12 | [8.3333, 16.667] | 13.211 | 10% |
| k | 0.00833333 | [0.0016667, 0.015] | 0.010781 | 29% |
| $R_m$ | 209 | [41.8, 376.2] | 220.67 | 6% |
| $a_1$ | 6.6 | [1.32, 11.88] | 10.275 | 56% |
| $C_1$ | 300 | [60, 540] | 421.29 | 40% |
| $C_2$ | 144 | [28.8, 259.2] | 52.345 | 64% |
| $C_4$ | 80 | [16, 144] | 116.6 | 46% |
| $C_5$ | 26 | [5.2, 46.8] | 10.478 | 60% |
| $U_b$ | 72 | [14.4, 129.6] | 93.165 | 29% |
| $U_0$ | 4 | [0.8, 7.2] | 2.3394 | 42% |
| $U_m$ | 90 | [18, 162] | 131.84 | 46% |
| $R_g$ | 180 | [36, 324] | 189.55 | 5% |
| alpha | 7.5 | [1.5, 13.5] | 5.5772 | 26% |
| beta | 1.772 | [0.3544, 3.1896] | 1.5966 | 10% |

## Verified vs assumed

| Statement | Status |
|---|---|
| R's raw variables all start at 0.0 | Verified (code, lines 14 to 30) |
| R's effective initial values listed above | Verified by recomputation of R's transforms; R not executed |
| R trains in float32 | Assumption (DeepXDE default); affects only the $\approx 10^{-8}$ residuals |
| O's centre initial values | Verified by instantiating O's code |
| O's random initial values for seeds 0 and 1 (Test 1) and seed 0 (Test 2) | Verified by re-running O's `initial_guess` with the same seeds |
| The paper's (2020) runs used R's initialisation | **Unknown.** R is the 2023 book-chapter code; P does not describe initialisation |
