# Mathematical notation audit

The three display blocks are LaTeX SVGs in PowerPoint. Their source is editable in EQUATIONS.tex. Inline expressions use editable PowerPoint runs. Existing research plots and their labels remain embedded as original artwork.

## Slide 1

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| Formula or quantities described on this slide | `t\in\{0,1799\}\ \mathrm{min}` | README.md, Method | Editable speaker notes |

## Slide 2

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| ⁻⁴ | `10^{-4}` | README.md, Results | Editable PowerPoint text |
| L2 | `L^2` | README.md, Results | Editable PowerPoint text |
| C2 | `C_2` | README.md, Results | Editable PowerPoint text |
| Formula or quantities described on this slide | `\varepsilon_s=\frac{\lVert\hat x_s-x_s\rVert_2}{\lVert x_s\rVert_2}\le1.8\times10^{-4}` | README.md, Error measures; results/validation/forward/metrics.csv | Editable speaker notes |
| Formula or quantities described on this slide | `C_2\colon\ 34.65\ \text{vs.}\ 144` | README.md, Convergence; results/validation | Editable speaker notes |

## Slide 3

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| Six ODEs | `\begin{aligned} \frac{\mathrm d I_p}{\mathrm dt}&=f_1(G)-E\left(\frac{I_p}{V_p}-\frac{I_i}{V_i}\right)-\frac{I_p}{t_p}\\[6pt] \frac{\mathrm d I_i}{\mathrm dt}&=E\left(\frac{I_p}{V_p}-\frac{I_i}{V_i}\right)-\frac{I_i}{t_i}\\[6pt] \frac{\mathrm d G}{\mathrm dt}&=f_4(h_3)+I_G(t)-f_2(G)-f_3(I_i)G\\[6pt] \frac{\mathrm d h_1}{\mathrm dt}&=\frac{I_p-h_1}{t_d},\quad \frac{\mathrm d h_2}{\mathrm dt}=\frac{h_1-h_2}{t_d},\quad \frac{\mathrm d h_3}{\mathrm dt}=\frac{h_2-h_3}{t_d} \end{aligned}` | README.md, Model; src/sbinn_ultradian/model.py, rhs | Vector SVG · artwork |
| Glucose uptake and meal forcing | `\begin{aligned} f_2(G)&=U_b\bigl(1-e^{-G/(C_2V_g)}\bigr) &&\text{insulin-independent uptake}\\[5pt] f_1,\ f_3,\ f_4&\colon\ \text{secretion, insulin-dependent uptake, hepatic production}\\[5pt] I_G(t)&=\sum_j m_j k e^{k(t_j-t)}H(t-t_j) &&m_j\ [\mathrm{mg}],\ t_j\ [\mathrm{min}] \end{aligned}` | README.md, Model; model.py, intake and rhs | Vector SVG · artwork |
| h₁ | `h_1` | README.md, Model | Editable PowerPoint text |
| h₂ | `h_2` | README.md, Model | Editable PowerPoint text |
| h₃ | `h_3` | README.md, Model | Editable PowerPoint text |
| f₂ | `f_2` | README.md, Model | Editable PowerPoint text |
| C₂ | `C_2` | README.md, Model | Editable PowerPoint text |
| f₃ | `f_3` | README.md, Model | Editable PowerPoint text |
| f₁ | `f_1` | README.md, Model | Editable PowerPoint text |
| f₄ | `f_4` | README.md, Model | Editable PowerPoint text |
| Formula or quantities described on this slide | `f_1(G)=\frac{R_m}{1+\exp(-G/(V_gC_1)+a_1)}` | README.md, Model; model.py | Editable speaker notes |
| Formula or quantities described on this slide | `f_3(I_i)=\frac{1}{C_3V_g}\left(U_0+\frac{U_m}{1+(\kappa I_i)^{-\beta}}\right),\quad\kappa=\frac{1/V_i+1/(Et_i)}{C_4}` | README.md, Model; model.py | Editable speaker notes |
| Formula or quantities described on this slide | `f_4(h_3)=\frac{R_g}{1+\exp[\alpha(h_3/(C_5V_p)-1)]},\quad H(0)=\tfrac12` | README.md, Model; model.py | Editable speaker notes |
| Formula or quantities described on this slide | `(t_j,m_j)\in\{(300,60),(650,40),(1100,50)\}\ (\mathrm{min},\mathrm g)` | README.md, Model | Editable speaker notes |

## Slide 4

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| Inverse output transform and loss | `\begin{aligned} \hat{\mathbf x}(t)&=\mathbf x(0)+\frac{t}{T}[\mathbf x(T)-\mathbf x(0)] +\tanh(t)\tanh(T-t)\boldsymbol{\gamma}\odot\mathbf N(t;\mathbf w)\\[5pt] r_s(t)&=\frac{\mathrm d\hat x_s}{\mathrm dt}(t)-f_s(\hat{\mathbf x}(t),t;\boldsymbol\theta)\\[5pt] \mathcal L(\mathbf w,\boldsymbol\theta)&= \sum_{s=1}^{6}\lambda_s\frac{1}{N_c}\sum_{n=1}^{N_c}r_s(t_n)^2 +\lambda_{\mathrm d}\frac{1}{N_o}\sum_{i=1}^{N_o}\bigl[\hat G(t_i)-G_i^{\mathrm{obs}}\bigr]^2 \end{aligned}` | README.md, SBINN approximation and Training objectives; src/sbinn_ultradian/sbinn.py, SBINN and train | Vector SVG · artwork |
| h₁ | `h_1` | README.md, Method and sbinn.py | Editable PowerPoint text |
| h₂ | `h_2` | README.md, Method and sbinn.py | Editable PowerPoint text |
| h₃ | `h_3` | README.md, Method and sbinn.py | Editable PowerPoint text |
| ⁻² | `10^{-2}` | README.md, Method and sbinn.py | Editable PowerPoint text |
| ⁻³ | `10^{-3}` | README.md, Method and sbinn.py | Editable PowerPoint text |
| Formula or quantities described on this slide | `\theta_j=\theta_j^{\min}+(\theta_j^{\max}-\theta_j^{\min})\frac{1+\tanh z_j}{2}` | README.md, SBINN approximation; sbinn.py | Editable speaker notes |
| Formula or quantities described on this slide | `\tilde t=0.01t,\quad\sin(\ell\tilde t),\quad\ell=1,\ldots,5` | README.md, SBINN approximation; sbinn.py | Editable speaker notes |
| Formula or quantities described on this slide | `(\lambda_1,\ldots,\lambda_6)=(1,1,10^{-2},1,1,1),\quad\lambda_{\mathrm d}=10^{-2}` | README.md, Training objectives; sbinn.py | Editable speaker notes |
| Formula or quantities described on this slide | `\boldsymbol\gamma=(1,1,100,1,1,1),\quad T=1799\ \mathrm{min},\quad N_c=1800,\quad N_o=362` | README.md, Method; sbinn.py; run_experiment.py | Editable speaker notes |

## Slide 5

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| h₁ | `h_1` | INVERSE_EXPERIMENT_PROTOCOL.md | Editable PowerPoint text |
| h₃ | `h_3` | INVERSE_EXPERIMENT_PROTOCOL.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `\hat{\mathbf x}(0)=\mathbf x(0),\quad \hat{\mathbf x}(T)=\mathbf x(T)\ \text{(inverse only for the terminal state)}` | README.md, Forward and inverse problems | Editable speaker notes |
| Formula or quantities described on this slide | `\hat{\mathbf x}_{\mathrm{fwd}}(t)=\mathbf x(0)+\tanh(t/10)\boldsymbol\gamma_{\mathrm{fwd}}\odot\mathbf N(t;\mathbf w)` | README.md, SBINN approximation; sbinn.py | Editable speaker notes |
| Formula or quantities described on this slide | `\boldsymbol\gamma_{\mathrm{fwd}}=(100,100,3000,100,100,100)` | README.md, SBINN approximation; sbinn.py | Editable speaker notes |

## Slide 6

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| ⁻⁴ | `10^{-4}` | MILESTONE_2_FORWARD_VALIDATION.md | Editable PowerPoint text |
| ⁻¹² | `10^{-12}` | MILESTONE_2_FORWARD_VALIDATION.md | Editable PowerPoint text |
| ⁻⁷ | `10^{-7}` | MILESTONE_2_FORWARD_VALIDATION.md | Editable PowerPoint text |
| L2 | `L^2` | MILESTONE_2_FORWARD_VALIDATION.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `\mathrm{rtol}=10^{-13},\quad\mathrm{atol}=\mathrm{rtol}\,(100,100,10^4,100,100,100)` | docs/audit/FORWARD_NUMERICAL_REFERENCE.md | Editable speaker notes |
| Formula or quantities described on this slide | `\varepsilon_s=\frac{\lVert\hat x_s-x_s\rVert_2}{\lVert x_s\rVert_2}` | docs/audit/MILESTONE_2_FORWARD_VALIDATION.md | Editable speaker notes |

## Slide 7

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| C2 | `C_2` | MILESTONE_3_INVERSE_REPRODUCTION.md | Editable PowerPoint text |
| tp | `t_p` | MILESTONE_3_INVERSE_REPRODUCTION.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `e_j=\frac{&#124;\hat\theta_j-\theta_j^\ast&#124;}{\theta_j^\ast}` | docs/audit/MILESTONE_3_INVERSE_REPRODUCTION.md | Editable speaker notes |

## Slide 8

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| Formula or quantities described on this slide | `\Delta(n)=\max_j\frac{&#124;\theta_j^{(n)}-\theta_j^{(n-50\,000)}&#124;}{&#124;\theta_j^{(n)}&#124;}\le0.01` | docs/audit/CONVERGENCE_ANALYSIS.md; scripts/convergence_diagnostics.py | Editable speaker notes |
| Formula or quantities described on this slide | `0\in\mathrm{CI}_{95\%}(b_{\mathrm{total}})\cap\mathrm{CI}_{95\%}(b_{\mathrm{data}})` | docs/audit/CONVERGENCE_ANALYSIS.md | Editable speaker notes |

## Slide 9

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| L2 | `L^2` | CONVERGENCE_ANALYSIS.md | Editable PowerPoint text |
| ⁻² | `10^{-2}` | CONVERGENCE_ANALYSIS.md | Editable PowerPoint text |
| ⁻³ | `10^{-3}` | CONVERGENCE_ANALYSIS.md | Editable PowerPoint text |
| ⁻⁴ | `10^{-4}` | CONVERGENCE_ANALYSIS.md | Editable PowerPoint text |
| C2 | `C_2` | CONVERGENCE_ANALYSIS.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `\Delta\colon\ 9.5\%\to 2.6\%\to 0.87\%` | docs/audit/CONVERGENCE_ANALYSIS.md | Editable speaker notes |

## Slide 10

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| C2 | `C_2` | PARAMETER_SENSITIVITY.md | Editable PowerPoint text |
| ⁻⁶ | `10^{-6}` | PARAMETER_SENSITIVITY.md | Editable PowerPoint text |
| σ₁ | `\sigma_1` | PARAMETER_SENSITIVITY.md | Editable PowerPoint text |
| ⁴ | `10^{4}` | PARAMETER_SENSITIVITY.md | Editable PowerPoint text |
| f₂ | `f_2` | PARAMETER_SENSITIVITY.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `S_{ij}=\frac{1}{\sqrt{362}\,G_{\mathrm{ref}}}\frac{\partial G(t_i;\boldsymbol\theta)}{\partial\ln\theta_j}` | docs/audit/PARAMETER_SENSITIVITY.md | Editable speaker notes |
| Formula or quantities described on this slide | `\#\{m:\sigma_m>10^{-6}\sigma_1\}=17,\quad\sigma_1/\sigma_{17}\approx2.5\times10^4` | docs/audit/PARAMETER_SENSITIVITY.md | Editable speaker notes |
| Formula or quantities described on this slide | `u=G/(C_2V_g),\quad\partial f_2/\partial\ln C_2=-U_bu e^{-u}` | docs/audit/PARAMETER_SENSITIVITY.md | Editable speaker notes |

## Slide 11

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| tp | `t_p` | PROFILE_ANALYSIS.md | Editable PowerPoint text |
| C2 | `C_2` | PROFILE_ANALYSIS.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `P_q(c)=\left(\frac{1}{362}\sum_{i=1}^{362}[G(t_i;\hat{\boldsymbol\theta}_q(c))-G_i^{\mathrm{obs}}]^2\right)^{1/2},\quad q\in\{C_2,t_p\}` | docs/audit/PROFILE_ANALYSIS.md; scripts/profile_analysis.py | Editable speaker notes |

## Slide 12

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| L2 | `L^2` | MILESTONE_4_IDENTIFIABILITY.md | Editable PowerPoint text |
| ⁻³ | `10^{-3}` | MILESTONE_4_IDENTIFIABILITY.md | Editable PowerPoint text |
| ⁻⁴ | `10^{-4}` | MILESTONE_4_IDENTIFIABILITY.md | Editable PowerPoint text |
| C2 | `C_2` | MILESTONE_4_IDENTIFIABILITY.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `\mathbf x(1799),\quad (t_j,m_j)=(2000\ \mathrm{min},100\ \mathrm g)` | docs/audit/INVERSE_EXPERIMENT_PROTOCOL.md | Editable speaker notes |

## Slide 13

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| C2 | `C_2` | MILESTONE_4_IDENTIFIABILITY.md | Editable PowerPoint text |
| ⁻⁷ | `10^{-7}` | MILESTONE_4_IDENTIFIABILITY.md | Editable PowerPoint text |
| Formula or quantities described on this slide | `\frac{\partial\mathbf x}{\partial\ln\theta_j}\approx\frac{\operatorname{Im}\mathbf x(\theta_j e^{\mathrm i h})}{h},\quad h=10^{-20}` | src/sbinn_ultradian/sensitivity.py; docs/audit/PARAMETER_SENSITIVITY.md | Editable speaker notes |

## Slide 14

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| L2 | `L^2` | README.md, Results | Editable PowerPoint text |
| ⁻⁴ | `10^{-4}` | README.md, Results | Editable PowerPoint text |
| ⁻³ | `10^{-3}` | README.md, Results | Editable PowerPoint text |
| C2 | `C_2` | README.md, Results | Editable PowerPoint text |
| f₂ | `f_2` | README.md, Results | Editable PowerPoint text |
| Formula or quantities described on this slide | `C_2\approx34.65,\quad C_2^\ast=144` | docs/audit/MILESTONE_4_IDENTIFIABILITY.md | Editable speaker notes |

## Slide 15

| Existing expression | LaTeX | Verification source | Rendering and editability |
|---|---|---|---|
| No changes to mathematical notation | | | |

## Saved numerical evidence

| Slide | Quantity | Saved or recomputed value | Slide value | File under `results/validation/` | Check |
|---|---|---:|---:|---|---|
| 2 | Maximum unseen relative error | 0.0001789786 | 0.00018 | `forward/metrics.csv` | Pass |
| 6 | Minimum unseen relative error | 8.740469e-05 | 8.7e-05 | `forward/metrics.csv` | Pass |
| 6 | Unseen point count | 18191 | 18191 | `forward/metrics.csv` | Pass |
| 6 | Minimum extrapolation relative error (%) | 16.68908 | 17 | `forward/metrics.csv` | Pass |
| 6 | Maximum extrapolation relative error (%) | 54.87512 | 55 | `forward/metrics.csv` | Pass |
| 6 | Maximum DOP853–Radau discrepancy | 4.7759846e-12 | 4.8e-12 | `forward/validation_summary.json` | Pass |
| 6 | DOP853 relative tolerance | 1e-13 | 1e-13 | `forward/validation_summary.json` | Pass |
| 7 | A median relative error (%) | 3.055304 | 3.1 | `inverse/run_summary.csv` | Pass |
| 7 | A parameters within 10% | 16 | 16 | `inverse/run_summary.csv` | Pass |
| 7 | B median relative error (%) | 4.369618 | 4.4 | `inverse/run_summary.csv` | Pass |
| 7 | B parameters within 10% | 13 | 13 | `inverse/run_summary.csv` | Pass |
| 7 | C median relative error (%) | 6.446187 | 6.4 | `inverse/run_summary.csv` | Pass |
| 7 | C parameters within 10% | 10 | 10 | `inverse/run_summary.csv` | Pass |
| 7 | D median relative error (%) | 8.604338 | 8.6 | `inverse/run_summary.csv` | Pass |
| 7 | D parameters within 10% | 11 | 11 | `inverse/run_summary.csv` | Pass |
| 7 | Minimum C2 estimate at 600k | 34.7338 | 34.7 | `inverse/parameter_comparison.csv` | Pass |
| 7 | Maximum C2 estimate at 600k | 35.65683 | 35.7 | `inverse/parameter_comparison.csv` | Pass |
| 7 | Paper Test 1 median error (%) | 5.2 | 5.2 | `inverse/parameter_comparison.csv` | Pass |
| 7 | Paper Test 1 count within 10% | 12 | 12 | `inverse/parameter_comparison.csv` | Pass |
| 8 | m3A_t1_center drift (%) | 7.1286658 | 7.1 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | m3B_t1_random_s0 drift (%) | 9.5285463 | 9.5 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | m3C_t1_random_s1 drift (%) | 5.7635868 | 5.8 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | m3D_t2_random_s0 drift (%) | 12.461891 | 12.5 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | Fewest drifting parameters | 6 | 6 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | Most drifting parameters | 12 | 12 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | Drift threshold (%) | 1 | 1 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | Window length | 50000 | 50000 | `identifiability/convergence_600k/convergence_report.json` | Pass |
| 8 | 700k drift (%) | 2.5639232 | 2.6 | `identifiability/convergence_700k/convergence_report.json` | Pass |
| 8 | 800k drift (%) | 0.87245215 | 0.87 | `identifiability/convergence_800k/convergence_report.json` | Pass |
| 9 | B600 median relative error (%) | 4.369618 | 4.4 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 9 | B600 C2 signed error (%) | -75.879306 | -75.9 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 9 | B800 median relative error (%) | 0.7293637 | 0.7 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 9 | B800 C2 signed error (%) | -75.934306 | -75.9 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 2 | C2 inferred value | 34.6546 | 34.65 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 2 | C2 nominal value | 144 | 144 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 9 | Test 1 parameter count | 17 | 17 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 9 | Count within 2.8% | 16 | 16 | `identifiability/extension_eval/parameter_comparison.csv` | Pass |
| 9 | B600 maximum latent error | 0.03723334 | 0.037 | `identifiability/extension_eval/state_metrics.csv` | Pass |
| 9 | B800 maximum latent error | 0.007823865 | 0.0078 | `identifiability/extension_eval/state_metrics.csv` | Pass |
| 12 | Minimum latent error | 0.004055031 | 0.0041 | `identifiability/extension_eval/state_metrics.csv` | Pass |
| 9 | B600 forecast glucose relative error | 0.004894867 | 0.0049 | `identifiability/extension_eval/forecast_metrics.csv` | Pass |
| 9 | B800 forecast glucose relative error | 0.0007842894 | 0.00078 | `identifiability/extension_eval/forecast_metrics.csv` | Pass |
| 10 | Numerical rank | 17 | 17 | `identifiability/sensitivity/sensitivity_report.json` | Pass |
| 10 | Relative rank tolerance | 1e-06 | 1e-06 | `identifiability/sensitivity/sensitivity_report.json` | Pass |
| 10 | Glucose matrix condition number | 25022.315 | 25000 | `identifiability/sensitivity/sensitivity_report.json` | Pass |
| 5 | Glucose observation count | 362 | 362 | `identifiability/sensitivity/sensitivity_report.json` | Pass |
| 13 | Complex-step vs finite differences, glucose | 9.733134e-07 | 9.7e-07 | `identifiability/sensitivity/sensitivity_report.json` | Pass |
| 10 | Minimum uptake fraction | 0.99682793 | 0.9968 | `identifiability/c2/c2_report.json` | Pass |
| 10 | Maximum removable uptake (mg/min) | 0.22838882 | 0.23 | `identifiability/c2/c2_report.json` | Pass |
| 11 | Terminal-state profile fits | 34 | 34 | `identifiability/profiles/profiles.csv` | Pass |
| 11 | Terminal-state fits at evaluation cap | 27 | 27 | `identifiability/profiles/profiles.csv` | Pass |
| 11 | C2 plateau RMSE (mg) | 0.16368487 | 0.16 | `identifiability/profiles/profiles.csv` | Pass |
| 13 | m3A_t1_center matched log lines | 58 | 58 | `inverse/interrupted_log_match.json` | Pass |
| 13 | m3B_t1_random_s0 matched log lines | 41 | 41 | `inverse/interrupted_log_match.json` | Pass |
