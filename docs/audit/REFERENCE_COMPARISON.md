# Reference comparison: paper, S4 Text, reference code, this project

Audit date: 2026-11-16. Auditor: Claude (Opus 5.5) in a Claude Code session.

## Sources

| ID | Source | Version / pin |
|---|---|---|
| P | Yazdani, Lu, Raissi, Karniadakis, PLoS Comput Biol 16(11): e1007575 (2020), main text | PDF from the provided reference package, `reference/yazdani2020_sbinn.pdf` |
| S4 | S4 Text, "Ultradian endocrine model" | `reference/pcbi.1007575.s004.pdf` |
| S3 | S3 Table (nominal values and ranges) | **Not obtained.** Referenced by P and S4 but not in the provided reference package |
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
| $\mathrm{d}I_p/\mathrm{d}t$ | $f_1(G)-E(I_p/V_p-I_i/V_i)-I_p/t_p$ | same | same | ✅ |
| $\mathrm{d}I_i/\mathrm{d}t$ | $E(I_p/V_p-I_i/V_i)-I_i/t_i$ | same | same | ✅ |
| $\mathrm{d}G/\mathrm{d}t$ | $f_4(h_3)+I_G(t)-f_2(G)-f_3(I_i)G$ | same | same | ✅ |
| $\mathrm{d}h_1/\mathrm{d}t$, $\mathrm{d}h_2/\mathrm{d}t$, $\mathrm{d}h_3/\mathrm{d}t$ | $(I_p-h_1)/t_d$, $(h_1-h_2)/t_d$, $(h_2-h_3)/t_d$ | same | same | ✅ |
| $f_1$ | $R_m/[1+\exp(-G/(V_g C_1)+a_1)]$ | NumPy: same. TF: $R_m\operatorname{sigmoid}(G/(V_g C_1)-a_1)$ (identical) | NumPy: same. Torch: sigmoid form | ✅ |
| $f_2$ | $U_b[1-\exp(-G/(C_2 V_g))]$ | same | same | ✅ |
| $f_3$ | $[U_0+U_m/(1+(\kappa I_i)^{-\beta})]/(C_3 V_g)$ | same. TF clamps $\kappa I_i\ge 10^{-3}$ | same. Torch clamps $\kappa I_i\ge 10^{-3}$ | ✅ (all three use $U_m$ as in S4. Sturis 1991 uses $U_m-U_0$.) |
| $f_4$ | $R_g/[1+\exp(\alpha(h_3/(C_5 V_p)-1))]$ | same. TF: $R_g\operatorname{sigmoid}(\alpha(1-h_3/(V_p C_5)))$ | same | ✅ |
| $\kappa$ | $(1/V_i+1/(Et_i))/C_4$ | same | same | ✅ |
| $I_G(t)$ | $\sum_j m_j k\exp(k(t_j-t))$, with $t\ge t_j$ implied | Heaviside of $t-t_j$ with midpoint $0.5$. TF: $0.5(\operatorname{sgn}(t-t_j)+1)$ | NumPy Heaviside with midpoint $0.5$. Torch: same sign formula as TF | ✅ |
| Julia FIM script (R) | — | $f_1$ uses $\exp(G/(V_g C_1)-a_1)$ and $f_4$ uses $\exp(\alpha(1-h_3/(V_p C_5)))$. Both exponents have opposite signs from S4. $C_3=1$ with unscaled $U_0$, $U_m$ | not used | ⚠️ R-internal inconsistency; does not affect O |

Numerical verification (2026-11-16): O's `simulate` vs R's `data_generation.py` output (`odeint`,
default tolerances), $t=0,\ldots,2999$ min, 4 meals: $\max\lvert O-R\rvert/\max\lvert R\rvert$ per state =
[$`1.0\times 10^{-7}`$, $5.6\times 10^{-8}$, $5.4\times 10^{-8}$, $7.1\times 10^{-8}$, $5.5\times 10^{-8}$, $4.6\times 10^{-8}$]. O's torch residual vs O's numpy RHS: agreement
to $10^{-9}$ (unit test). O's LSODA vs `odeint` with hmax = 1: $3\times 10^{-10}$.

## 2. Parameters, units, initial conditions, meals

| Item | P / S4 | R | O | Verdict |
|---|---|---|---|---|
| Nominal values | Table 5 of P lists $V_p$ 3, $V_i$ 11, $V_g$ 10, E 0.2, $t_p$ 6, $t_i$ 100, $t_d$ 12, k 0.0083, $R_m$ 209, $a_1$ 6.6, $C_1$ 300, $C_2$ 144, $C_4$ 80, $C_5$ 26, $U_b$ 72, $U_0/C_3$ 0.04, $U_m/C_3$ 0.9, $R_g$ 180, $\alpha$ 7.5, $\beta$ 1.772 | data: same, with $k = 1/120$ and $C_3 = 100$, $U_0 = 4$, $U_m = 90$ | same as R data generator | ✅ (P prints $k = 0.0083$; data uses 1/120 = 0.008333) |
| Inferred set, Test 1 | 17: all except $V_p$, $V_i$, $V_g$ ($C_3$ fixed; only $U_0/C_3$, $U_m/C_3$ reported) | 17 variables, same names | `TEST1_PARAMS`, same 17 | ✅ |
| Inferred set, Test 2 | 20: Test 1 plus $V_p$, $V_i$, $V_g$ | **no Test 2 code in R** | `TEST2_PARAMS` (20) | ❓ O's Test 2 bounds for volumes are assumptions |
| State units | S4 states $x(0)$ as concentrations (µU/ml, mg/dl) | amounts: $[12\cdot3,4\cdot11,110V_g^2,0,0,0]$ = [36 mU, 44 mU, 11000 mg, 0, 0, 0] | [36, 44, 11000, 0, 0, 0] with unit comments | ✅ numerically; ⚠️ R writes $110V_g^2$ which equals 110 mg/dl × 100 dl only because $V_g = 10$ |
| h1..h3 units | not stated | $I_p$ units (mU) | mU | ✅ |
| Meal amounts | (300, 60), (650, 40), (1100, 50) in g | $60\times 10^{3}$, $40\times 10^{3}$, $50\times 10^{3}$ mg (+ $100\times 10^{3}$ at 2000 for forecast) | same | ✅ (g → mg since G is in mg) |
| Forecast meal | (2000 min, 100 g) | same | same, never used in training | ✅ |

## 3. Search bounds (verified by computation, see PARAMETER_INITIALIZATION_AUDIT.md)

| Parameter | P | R | O | Verdict |
|---|---|---|---|---|
| E | "range of seven parameters adopted from [38]" | [0.1, 0.3] | [0.1, 0.3] | ✅ R = O; ❓ vs P/S3 |
| $t_p$ | idem | [4, 8] | [4, 8] | ✅ R = O |
| $t_i$ | idem | [60, 140] | [60, 140] | ✅ R = O |
| $t_d$ | idem | [25/3, 50/3] | [25/3, 50/3] | ✅ R = O |
| 3 further "literature range" parameters | P says seven | **only four special ranges in R** | follows R | ⚠️ P vs R; S3 needed to resolve |
| k | (0.2x, 1.8x) | 0.2·0.0083 to 1.8·0.0083 = [0.00166, 0.01494] | 0.2/120 to 1.8/120 = [0.0016667, 0.015] | ⚠️ O differs from R (O centred on the true 1/120; R on 0.0083) |
| other 12 | (0.2x, 1.8x) | (0.2x, 1.8x) | (0.2x, 1.8x) | ✅ |
| $V_p$, $V_i$, $V_g$ (Test 2) | not stated (S3) | absent | (0.2x, 1.8x) | ❓ assumption |

## 4. Data, time domain, sampling

| Item | P | R | O | Verdict |
|---|---|---|---|---|
| Training window | 0 to 1800 min | $t=0,1,\ldots,1799$ (first 1800 rows) | $t=0,1,\ldots,1799$ | ✅ R = O |
| Observed state | G only | G only (`PointSetBC`, component 2) | G only | ✅ |
| Number of observations | Fig 7: 360; Fig 8 caption: 600 | n//5 = 360 random interior + 2 endpoints = 362 | 360 random interior + 2 endpoints | ⚠️ P internally inconsistent; O = R |
| Sampling seed | — | unseeded `np.random.choice` | `default_rng(data_seed)` | ✅ O more reproducible |
| Noise | none for this model | none | none in reported runs (`--noise` option exists) | ✅ |
| Unobserved states | $I_p$, $I_i$, $h_1$, $h_2$, $h_3$ | same | same | ✅ |
| Auxiliary data | Eq. 6: full state at T0 and T1 = final time | hard-coded in output transform with true $x(0)$ and $x(1799)$ of all 6 states | same hard constraint | ✅ consistent, but see audit finding H1 (all 6 states at T1 are given) |

## 5. Network, transforms, normalisation

| Item | P | R (TF / JAX) | R (PyTorch) | O | Verdict |
|---|---|---|---|---|---|
| Input scaling | $\tilde t=t/T$ | $0.01t$ inside feature transform | same | $0.01t$ | ✅ R = O ($0.01\ne 1/1799$; R's choice) |
| Feature layer | $\tilde t,\sin(\tilde t),\ldots,\sin(5\tilde t)$ (Table 2) | same | same | same | ✅ |
| Hidden layers | Table 1: "depth 4, width 128" | FNN [1] + [128]×3 + [6] | [6] + [128]×3 + [6] | $3 \times 128$ | ⚠️ P "depth 4" likely counts weight layers; O = R |
| Activation | swish | "swish" | "swish" | `nn.SiLU` (= swish, $\beta = 1$) | ✅ |
| Initialiser | — | "Glorot normal" (TF: truncated normal), zero bias | DeepXDE torch: `xavier_normal_` | `xavier_normal_`, zero bias | ⚠️ minor: O not truncated vs TF |
| Output scaling | k_s = mean magnitude of x_s | factor [1, 1, $10^{2}$, 1, 1, 1] on raw output | same | same (inverse); forward uses [100, 100, 3000, 100, 100, 100] | ⚠️ R deviates from P's rule; O = R for inverse |
| Output transform | not described (aux is a loss term in P) | linear interpolation through $\mathbf{x}(0)$ and $\mathbf{x}(1799)$ plus $\tanh(t)\tanh(1799-t)\boldsymbol{\gamma}\odot\mathbf N(t)$ | same | same for inverse; forward: $\mathbf{x}(0)+\tanh(t/10)\boldsymbol{\gamma}\odot\mathbf N(t)$ | ⚠️ P uses a soft aux loss, R and O a hard constraint |
| Parameter transform | not described | $p=p_{\min}+(p_{\max}-p_{\min})(\tanh r+1)/2$, $r_0 = 0$ | **values divided by 100 for $R_m$, $C_1$, $C_2$, $C_4$, $C_5$, $U_b$, $U_0$, $U_m$, $R_g$ and $C_3$, while data and ODE stay in physical units** | tanh bounded, float64 raw | ⚠️ R-PyTorch is not equivalent to R-TF (only $f_3$ is invariant to the /100; $f_1$, $f_2$, $f_4$ and $\kappa$ change) |

## 6. Losses, optimiser, schedule

| Item | P | R | O | Verdict |
|---|---|---|---|---|
| Data loss | MSE on G, weight $w_data$ | MSE, weight $10^{-2}$ | MSE, weight $10^{-2}$ | ✅ R = O |
| ODE loss | per-state MSE with weights | weights [1, 1, $10^{-2}$, 1, 1, 1] | same | ✅ R = O |
| Aux loss | Eq. 6 soft term | hard constraint | hard constraint | ⚠️ (see §5) |
| Collocation | equispaced | anchors = 1800 integer times | 1800 integer times | ✅ |
| Derivatives | AD | reverse-mode jacobian per output | forward-mode `jvp`, all outputs at once | ✅ (tested vs autograd) |
| Optimiser | Adam, lr $10^{-3}$, full batch | same | same (constant lr for inverse) | ✅ |
| Stage 1 | data + aux only, 2000 iters (Table 1) | ODE weights 0, 10 000 iters, net only | data only, 10 000 iters, net only | ⚠️ P vs R; O = R |
| Stage 2 | all losses, $6\times 10^{5}$ iters (Table 1) | $10^{6}$ iters, new Adam, params trainable | $6\times 10^{5}$ iters, new Adam, params trainable | ⚠️ O mixes R (stage 1) and P (stage 2) |
| Parameter init | not described | raw $r = 0$ (centre of range) | "center" (= R) or "random" (inner 80% of range) | ⚠️ see PARAMETER_INITIALIZATION_AUDIT.md |
| Model selection | — | last iterate | last iterate | ✅ |

## 7. Reference-code post-processing defect (R only)

`variable_to_parameter_transform.py` reads CSV column 1 as `ti` and column 2 as `tp`, but
`var_list_` (and therefore `VariableValue`) writes `E, tp, ti, td, ...`. Reported `tp` is the
tp-transform of the raw $t_i$ variable and vice versa. Verified by reading the code at `2d2639a`; not
executed. Any parameter table produced by R's pipeline swaps the raw tp/ti variables. Does not affect O, which logs
named values directly.
