# Reference comparison: paper, S4 Text, reference code, this project

Audit date: 2026-11-16. Auditor: Claude (Opus 5.5) in a Claude Code session.

## Sources

| ID | Source | Version / pin |
|---|---|---|
| P | Yazdani, Lu, Raissi, Karniadakis, PLoS Comput Biol 16(11): e1007575 (2020), main text | PDF from assignment zip, `reference/yazdani2020_sbinn.pdf` |
| S4 | S4 Text, "Ultradian endocrine model" | `reference/pcbi.1007575.s004.pdf` |
| S3 | S3 Table (nominal values and ranges) | **Not obtained.** Referenced by P and S4 but not in the assignment zip |
| R | `lu-group/sbinn`, cloned 2026-11-16 | commit `2d2639a83e799fed32ee0a2d805ac5e87e38915e` (2025-03-19, "Add JAX backend support"); files `sbinn/data_generation.py`, `sbinn/sbinn_tf.py`, `sbinn/sbinn_pytorch.py`, `sbinn/sbinn_jax.py`, `sbinn/variable_to_parameter_transform.py`, `practical_identifiability.jl`, `structural_identifiability.ipynb` |
| O | This project | commit `cb047fc` plus uncommitted `docs/STATUS.md` edit |

Note on provenance: the README of R cites the 2023 book chapter (Daneker, Zhang, Karniadakis, Lu,
*Computational Modeling of Signaling Networks*, Springer, doi 10.1007/978-1-0716-3008-2_4), not the
2020 paper. R is therefore the authors' later public code for the same model, not a verified
artefact of the 2020 runs. Where P and R disagree, neither is assumed authoritative.

Legend: ✅ consistent; ⚠️ discrepancy (explained); ❓ cannot be verified.

## 1. Governing equations (S6) and nonlinear terms (S7)

| Item | S4 | R (`data_generation.py`, `sbinn_tf.py`) | O (`model.py`, `sbinn.py`) | Verdict |
|---|---|---|---|---|
| dIp/dt | f1(G) − E(Ip/Vp − Ii/Vi) − Ip/tp | same | same | ✅ |
| dIi/dt | E(Ip/Vp − Ii/Vi) − Ii/ti | same | same | ✅ |
| dG/dt | f4(h3) + IG(t) − f2(G) − f3(Ii) G | same | same | ✅ |
| dh1, dh2, dh3 | (Ip − h1)/td, (h1 − h2)/td, (h2 − h3)/td | same | same | ✅ |
| f1 | Rm / (1 + exp(−G/(Vg C1) + a1)) | numpy: same; TF: Rm·sigmoid(G/(Vg C1) − a1) (identical) | numpy: same; torch: sigmoid form | ✅ |
| f2 | Ub (1 − exp(−G/(C2 Vg))) | same | same | ✅ |
| f3 | (1/(C3 Vg)) (U0 + Um/(1 + (κ Ii)^−β)) | same; TF clamps κ Ii ≥ 1e-3 | same; torch clamps κ Ii ≥ 1e-3 | ✅ (S4 uses Um, not Um − U0 as in Sturis 1991; all three agree with S4) |
| f4 | Rg / (1 + exp(α (h3/(C5 Vp) − 1))) | same; TF: Rg·sigmoid(α(1 − h3/(Vp C5))) | same | ✅ |
| κ | (1/C4)(1/Vi + 1/(E ti)) | same | same | ✅ |
| IG(t) | Σ m_j k exp(k(t_j − t)), "t ≥ t_j" implied | Heaviside(t − t_j, 0.5); TF: 0.5(sign(dt) + 1) | numpy heaviside(·, 0.5); torch 0.5(sign + 1) | ✅ |
| Julia FIM script (R) | — | f1 uses exp(+G/(Vg C1) − a1), f4 uses exp(α(1 − h3/(Vp C5))): both exponents sign-flipped vs S4; C3 = 1 with unscaled U0, Um | not used | ⚠️ R-internal inconsistency; does not affect O |

Numerical verification (2026-11-16): O's `simulate` vs R's `data_generation.py` output (`odeint`,
default tolerances), t = 0..2999 min, 4 meals: max |O − R| / max|R| per state =
[1.0e-7, 5.6e-8, 5.4e-8, 7.1e-8, 5.5e-8, 4.6e-8]. O's torch residual vs O's numpy RHS: agreement
to 1e-9 (unit test). O's LSODA vs `odeint` with hmax = 1: 3e-10.

## 2. Parameters, units, initial conditions, meals

| Item | P / S4 | R | O | Verdict |
|---|---|---|---|---|
| Nominal values | Table 5 of P lists Vp 3, Vi 11, Vg 10, E 0.2, tp 6, ti 100, td 12, k 0.0083, Rm 209, a1 6.6, C1 300, C2 144, C4 80, C5 26, Ub 72, U0/C3 0.04, Um/C3 0.9, Rg 180, α 7.5, β 1.772 | data: same, with k = 1/120 and C3 = 100, U0 = 4, Um = 90 | same as R data generator | ✅ (P prints k = 0.0083; data uses 1/120 = 0.008333) |
| Inferred set, Test 1 | 17: all except Vp, Vi, Vg (C3 fixed; only U0/C3, Um/C3 reported) | 17 variables, same names | `TEST1_PARAMS`, same 17 | ✅ |
| Inferred set, Test 2 | 20: Test 1 plus Vp, Vi, Vg | **no Test 2 code in R** | `TEST2_PARAMS` (20) | ❓ O's Test 2 bounds for volumes are assumptions |
| State units | S4 states x(0) as concentrations (µU/ml, mg/dl) | amounts: [12·3, 4·11, 110·Vg², 0, 0, 0] = [36 mU, 44 mU, 11000 mg, 0, 0, 0] | [36, 44, 11000, 0, 0, 0] with unit comments | ✅ numerically; ⚠️ R writes 110·Vg² which equals 110 mg/dl × 100 dl only because Vg = 10 |
| h1..h3 units | not stated | Ip units (mU) | mU | ✅ |
| Meal amounts | (300, 60), (650, 40), (1100, 50) in g | 60e3, 40e3, 50e3 mg (+ 100e3 at 2000 for forecast) | same | ✅ (g → mg since G is in mg) |
| Forecast meal | (2000 min, 100 g) | same | same, never used in training | ✅ |

## 3. Search bounds (verified by computation, see PARAMETER_INITIALIZATION_AUDIT.md)

| Parameter | P | R | O | Verdict |
|---|---|---|---|---|
| E | "range of seven parameters adopted from [38]" | [0.1, 0.3] | [0.1, 0.3] | ✅ R = O; ❓ vs P/S3 |
| tp | idem | [4, 8] | [4, 8] | ✅ R = O |
| ti | idem | [60, 140] | [60, 140] | ✅ R = O |
| td | idem | [25/3, 50/3] | [25/3, 50/3] | ✅ R = O |
| 3 further "literature range" parameters | P says seven | **only four special ranges in R** | follows R | ⚠️ P vs R; S3 needed to resolve |
| k | (0.2x, 1.8x) | 0.2·0.0083 to 1.8·0.0083 = [0.00166, 0.01494] | 0.2/120 to 1.8/120 = [0.0016667, 0.015] | ⚠️ O differs from R (O centred on the true 1/120; R on 0.0083) |
| other 12 | (0.2x, 1.8x) | (0.2x, 1.8x) | (0.2x, 1.8x) | ✅ |
| Vp, Vi, Vg (Test 2) | not stated (S3) | absent | (0.2x, 1.8x) | ❓ assumption |

## 4. Data, time domain, sampling

| Item | P | R | O | Verdict |
|---|---|---|---|---|
| Training window | 0 to 1800 min | t = 0, 1, ..., 1799 (first 1800 rows) | t = 0, 1, ..., 1799 | ✅ R = O |
| Observed state | G only | G only (`PointSetBC`, component 2) | G only | ✅ |
| Number of observations | Fig 7: 360; Fig 8 caption: 600 | n//5 = 360 random interior + 2 endpoints = 362 | 360 random interior + 2 endpoints | ⚠️ P internally inconsistent; O = R |
| Sampling seed | — | unseeded `np.random.choice` | `default_rng(data_seed)` | ✅ O more reproducible |
| Noise | none for this model | none | none in reported runs (`--noise` option exists) | ✅ |
| Unobserved states | Ip, Ii, h1, h2, h3 | same | same | ✅ |
| Auxiliary data | Eq. 6: full state at T0 and T1 = final time | hard-coded in output transform with true x(0) and x(1799) of all 6 states | same hard constraint | ✅ consistent, but see audit finding H1 (all 6 states at T1 are given) |

## 5. Network, transforms, normalisation

| Item | P | R (TF / JAX) | R (PyTorch) | O | Verdict |
|---|---|---|---|---|---|
| Input scaling | t~ = t/T | 0.01 t inside feature transform | same | 0.01 t | ✅ R = O (0.01 ≠ 1/1799; R's choice) |
| Feature layer | t~, sin t~, ..., sin 5t~ (Table 2) | same | same | same | ✅ |
| Hidden layers | Table 1: "depth 4, width 128" | FNN [1] + [128]×3 + [6] | [6] + [128]×3 + [6] | 3 × 128 | ⚠️ P "depth 4" likely counts weight layers; O = R |
| Activation | swish | "swish" | "swish" | `nn.SiLU` (= swish, β = 1) | ✅ |
| Initialiser | — | "Glorot normal" (TF: truncated normal), zero bias | DeepXDE torch: `xavier_normal_` | `xavier_normal_`, zero bias | ⚠️ minor: O not truncated vs TF |
| Output scaling | k_s = mean magnitude of x_s | factor [1, 1, 1e2, 1, 1, 1] on raw output | same | same (inverse); forward uses [100, 100, 3000, 100, 100, 100] | ⚠️ R deviates from P's rule; O = R for inverse |
| Output transform | not described (aux is a loss term in P) | linear(t) through x(0), x(1799) + tanh(t) tanh(1799 − t) · s · N | same | same for inverse; forward: x0 + tanh(t/10) s N | ⚠️ P uses a soft aux loss, R and O a hard constraint |
| Parameter transform | not described | p = lo + (hi − lo)(tanh r + 1)/2, r₀ = 0 | **values divided by 100 for Rm, C1, C2, C4, C5, Ub, U0, Um, Rg and C3, while data and ODE stay in physical units** | tanh bounded, float64 raw | ⚠️ R-PyTorch is not equivalent to R-TF (only f3 is invariant to the /100; f1, f2, f4 and κ change) |

## 6. Losses, optimiser, schedule

| Item | P | R | O | Verdict |
|---|---|---|---|---|
| Data loss | MSE on G, weight w_data | MSE, weight 1e-2 | MSE, weight 1e-2 | ✅ R = O |
| ODE loss | per-state MSE with weights | weights [1, 1, 1e-2, 1, 1, 1] | same | ✅ R = O |
| Aux loss | Eq. 6 soft term | hard constraint | hard constraint | ⚠️ (see §5) |
| Collocation | equispaced | anchors = 1800 integer times | 1800 integer times | ✅ |
| Derivatives | AD | reverse-mode jacobian per output | forward-mode `jvp`, all outputs at once | ✅ (tested vs autograd) |
| Optimiser | Adam, lr 1e-3, full batch | same | same (constant lr for inverse) | ✅ |
| Stage 1 | data + aux only, 2000 iters (Table 1) | ODE weights 0, 10 000 iters, net only | data only, 10 000 iters, net only | ⚠️ P vs R; O = R |
| Stage 2 | all losses, 6 × 10^5 iters (Table 1) | 1 × 10^6 iters, new Adam, params trainable | 6 × 10^5 iters, new Adam, params trainable | ⚠️ O mixes R (stage 1) and P (stage 2) |
| Parameter init | not described | raw r = 0 (centre of range) | "center" (= R) or "random" (inner 80% of range) | ⚠️ see PARAMETER_INITIALIZATION_AUDIT.md |
| Model selection | — | last iterate | last iterate | ✅ |

## 7. Reference-code post-processing defect (R only)

`variable_to_parameter_transform.py` reads CSV column 1 as `ti` and column 2 as `tp`, but
`var_list_` (and therefore `VariableValue`) writes `E, tp, ti, td, ...`. Reported `tp` is the
tp-transform of the raw ti variable and vice versa. Verified by reading the code at `2d2639a`; not
executed. Any parameter table produced by R's pipeline swaps the raw tp/ti variables. Does not affect O, which logs
named values directly.
