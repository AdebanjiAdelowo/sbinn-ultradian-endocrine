# Slide notes

## Slide 1

Purpose. This talk answers one question: can a systems-biology-informed neural network (SBINN) reconstruct the ultradian glucose-insulin dynamics and recover the physiological parameters from limited observations?

What was done. An independent PyTorch re-implementation of the SBINN of Yazdani, Lu, Raissi and Karniadakis (PLoS Comput Biol 2020) for the Sturis et al. (1991) ultradian model. Milestones: audit of the model and of the authors' public code, forward validation, inverse reproduction (Test 1 and Test 2), and a convergence and identifiability analysis.

Scope of the claims. All observations are synthetic and noise-free. The inverse experiments know the full six-dimensional state at t = 0 and t = 1799 min. The authors' public code (lu-group/sbinn, commit 2d2639a) accompanies a 2023 book chapter and is not verified to be the 2020 paper's code.

LaTeX source

\[
t\in\{0,1799\}\ \mathrm{min}
\]

## Slide 2

Main message. Optimization convergence and parameter identifiability are different issues, and this study separates them.

Left card. Forward problem (all 21 parameters known, only x(0) imposed): relative L2 error at 18,191 unseen interior times (interpolation inside [0, 1799] min, not extrapolation) is 8.7e-5 (Ii) to 1.8e-4 (Ip). Source: results/validation/forward/metrics.csv.

Middle card. Inverse run B (Test 1, random initialization, seed 0). At the locked 600k iterations the median parameter error was 4.4%, but parameters were still drifting by 9.5% per 50k iterations. A controlled extension to 800k met a convergence criterion fixed in advance; then 16 of 17 parameters are within 2.8% of the ground truth (median 0.7%). Only run B was extended. Source: extension_eval/parameter_comparison.csv, CONVERGENCE_ANALYSIS.md.

Right card. C2 stays 75.9% low (34.65 vs 144) in every run and does not move during the extension. Glucose depends very weakly on C2 because the term it controls is saturated. This is a practical (weak) identifiability limitation of this experimental design, not a proof of structural non-identifiability: the local sensitivity matrix has full numerical rank 17 and the C2 profile has its minimum at the truth.

Caveat repeated on purpose: synthetic, noise-free data, and the inverse problems also know the full state at both ends of the window.

LaTeX source

\[
\varepsilon_s=\frac{\lVert\hat x_s-x_s\rVert_2}{\lVert x_s\rVert_2}\le1.8\times10^{-4}
\]

\[
C_2\colon\ 34.65\ \text{vs.}\ 144
\]

## Slide 3

Model (Sturis et al. 1991, as stated in S4 Text of Yazdani et al. 2020). Six states: plasma insulin Ip and remote (interstitial) insulin Ii in mU, glucose G in mg, and a three-stage delay filter h1, h2, h3 in mU that carries plasma insulin to hepatic glucose production. States are amounts; concentrations follow by dividing by the volumes Vp = 3 l, Vi = 11 l, Vg = 10 l. Time in minutes.

Physical reading of the equations. Ip: secretion f1 driven by glucose, exchange with the remote compartment at rate E, clearance with time constant tp. Ii: exchange in, clearance with ti. G: hepatic production f4 (suppressed by delayed insulin h3), meal input IG(t), insulin-independent uptake f2 (brain, nerve cells) and insulin-dependent uptake f3(Ii) G (muscle, fat). h1 to h3: a delay chain with time constant td.

Why C2 matters later. f2 = Ub (1 − exp(−G/(C2 Vg))). At the glucose levels of this experiment G/(C2 Vg) is 5.75 to 13.0 at the true C2 = 144, so f2 is already within 0.32% of its plateau Ub. That saturation is the reason C2 is hard to infer.

Meals. Training window 0 to 1799 min with meals of 60, 40 and 50 g at t = 300, 650 and 1100 min; a 100 g meal at t = 2000 min is used only for forecasting. Nominal values follow the authors' data generator (k = 1/120 per min, Um = 90).

Verification. Our simulator agrees with the authors' data generator to within 1.0e-7 relative (MILESTONE_1_AUDIT.md).

The nonlinear functions below follow the S4 model. The training residual floors the argument of the uptake power at 10⁻³. H is the Heaviside step function.

LaTeX source

\[
\begin{aligned}
\frac{\mathrm d I_p}{\mathrm dt}&=f_1(G)-E\left(\frac{I_p}{V_p}-\frac{I_i}{V_i}\right)-\frac{I_p}{t_p}\\[6pt]
\frac{\mathrm d I_i}{\mathrm dt}&=E\left(\frac{I_p}{V_p}-\frac{I_i}{V_i}\right)-\frac{I_i}{t_i}\\[6pt]
\frac{\mathrm d G}{\mathrm dt}&=f_4(h_3)+I_G(t)-f_2(G)-f_3(I_i)G\\[6pt]
\frac{\mathrm d h_1}{\mathrm dt}&=\frac{I_p-h_1}{t_d},\quad
\frac{\mathrm d h_2}{\mathrm dt}=\frac{h_1-h_2}{t_d},\quad
\frac{\mathrm d h_3}{\mathrm dt}=\frac{h_2-h_3}{t_d}
\end{aligned}
\]

\[
\begin{aligned}
f_2(G)&=U_b\bigl(1-e^{-G/(C_2V_g)}\bigr) &&\text{insulin-independent uptake}\\[5pt]
f_1,\ f_3,\ f_4&\colon\ \text{secretion, insulin-dependent uptake, hepatic production}\\[5pt]
I_G(t)&=\sum_j m_j k e^{k(t_j-t)}H(t-t_j) &&m_j\ [\mathrm{mg}],\ t_j\ [\mathrm{min}]
\end{aligned}
\]

\[
f_1(G)=\frac{R_m}{1+\exp(-G/(V_gC_1)+a_1)}
\]

\[
f_3(I_i)=\frac{1}{C_3V_g}\left(U_0+\frac{U_m}{1+(\kappa I_i)^{-\beta}}\right),\quad\kappa=\frac{1/V_i+1/(Et_i)}{C_4}
\]

\[
f_4(h_3)=\frac{R_g}{1+\exp[\alpha(h_3/(C_5V_p)-1)]},\quad H(0)=\tfrac12
\]

\[
(t_j,m_j)\in\{(300,60),(650,40),(1100,50)\}\ (\mathrm{min},\mathrm g)
\]

## Slide 4

Architecture (as in the authors' public code, lu-group/sbinn@2d2639a). Input t; features t~ = 0.01 t and sin(ℓ t~), ℓ = 1..5, which encode the ultradian periodicity; three hidden layers of 128 swish (SiLU) units; six outputs. Implemented independently in PyTorch, not DeepXDE.

Output transform (inverse problems). x̂(t) = x0 + (t/T)(xT − x0) + tanh(t) tanh(T − t) s ⊙ N(t), with T = 1799 min and s = [1, 1, 100, 1, 1, 1]. This imposes x(0) and x(1799) exactly: a hard version of the paper's auxiliary loss (Eq. 6). The forward problem uses x0 + tanh(t/10) s N(t) instead, so only x(0) is imposed.

Loss. ODE residual at the 1,800 collocation times t = 0, 1, ..., 1799 for each of the six equations, weights λ = [1, 1, 0.01, 1, 1, 1], plus the glucose data misfit with λd = 0.01. Time derivatives come from one forward-mode automatic-differentiation pass for all six outputs (verified against reverse mode).

Parameters. Each inferred parameter is bounded: p = lo + (hi − lo)(tanh r + 1)/2, with search ranges from the reference code (mostly 0.2 to 1.8 times the nominal value).

Training. Stage 1: 10,000 Adam steps on the data only (network weights). Stage 2: 600,000 joint Adam steps on the network and the parameters, learning rate 1e-3 constant. Table 1 of the paper lists 2,000 + 600,000; the reference code uses 10,000 + up to 1,000,000. The locked protocol is therefore a documented reproduction variant.

The symbols N_c and N_o denote collocation and glucose-observation counts. The first stage uses the weighted data term alone. The second stage uses the displayed joint objective. Gamma scales the inverse output and the circle-dot denotes elementwise multiplication.

LaTeX source

\[
\begin{aligned}
\hat{\mathbf x}(t)&=\mathbf x(0)+\frac{t}{T}[\mathbf x(T)-\mathbf x(0)]
+\tanh(t)\tanh(T-t)\boldsymbol{\gamma}\odot\mathbf N(t;\mathbf w)\\[5pt]
r_s(t)&=\frac{\mathrm d\hat x_s}{\mathrm dt}(t)-f_s(\hat{\mathbf x}(t),t;\boldsymbol\theta)\\[5pt]
\mathcal L(\mathbf w,\boldsymbol\theta)&=
\sum_{s=1}^{6}\lambda_s\frac{1}{N_c}\sum_{n=1}^{N_c}r_s(t_n)^2
+\lambda_{\mathrm d}\frac{1}{N_o}\sum_{i=1}^{N_o}\bigl[\hat G(t_i)-G_i^{\mathrm{obs}}\bigr]^2
\end{aligned}
\]

\[
\theta_j=\theta_j^{\min}+(\theta_j^{\max}-\theta_j^{\min})\frac{1+\tanh z_j}{2}
\]

\[
\tilde t=0.01t,\quad\sin(\ell\tilde t),\quad\ell=1,\ldots,5
\]

\[
(\lambda_1,\ldots,\lambda_6)=(1,1,10^{-2},1,1,1),\quad\lambda_{\mathrm d}=10^{-2}
\]

\[
\boldsymbol\gamma=(1,1,100,1,1,1),\quad T=1799\ \mathrm{min},\quad N_c=1800,\quad N_o=362
\]

## Slide 5

Read this table as the information budget of each experiment. It matters for every result that follows.

Forward problem. All 21 parameters are known; the network sees only the ODE residual, the meal forcing and x(0). No data and no terminal state. This is an extension of the published methodology: the paper and the reference code contain no standalone forward experiment for this model.

Inverse problems. The network sees 362 noise-free glucose values (360 random interior times, seeded, plus t = 0 and 1799), and the full true state at both t = 0 and t = 1799 min, imposed exactly. The interior trajectories of Ip, Ii, h1, h2, h3 are never observed. The inverse problem therefore does not use glucose alone.

Runs. A: Test 1, centred initialization (reference style). B: Test 1, random initialization, seed 0. C: Test 1, random, seed 1. D: Test 2 (volumes Vp, Vi, Vg also unknown), random, seed 0. Test 2 volume bounds (0.2 to 1.8 times nominal) are an assumption: the paper does not state them.

Initialization effect. The reference code initializes every parameter at the centre of its search range. Because the ranges are centred on the truth, 15 of 17 Test 1 parameters start at the ground truth in the reference code (k 0.40% off, td 4.17% off) and 16 of 17 in our centred mode. Run A therefore tests stability at the answer, not recovery. Random initialization (uniform in the inner 80% of each range) is the honest test; it is still informed by ranges centred on the truth.

The 360 interior glucose observations are sampled uniformly without replacement from the integer-minute grid. The other two observations occur at the endpoints. In the forward transform, the time constant is 10 minutes.

LaTeX source

\[
\hat{\mathbf x}(0)=\mathbf x(0),\quad \hat{\mathbf x}(T)=\mathbf x(T)\ \text{(inverse only for the terminal state)}
\]

\[
\hat{\mathbf x}_{\mathrm{fwd}}(t)=\mathbf x(0)+\tanh(t/10)\boldsymbol\gamma_{\mathrm{fwd}}\odot\mathbf N(t;\mathbf w)
\]

\[
\boldsymbol\gamma_{\mathrm{fwd}}=(100,100,3000,100,100,100)
\]

## Slide 6

Numerical reference. The ODE is solved with DOP853 at rtol 1e-13, restarting the integrator at every meal so no step crosses the jump of the meal input. A Radau cross-check agrees to at most 4.8e-12 relative per state; our simulator agrees with the authors' data generator to 1.0e-7 (their odeint tolerance). Source: results/validation/forward/validation_summary.json, MILESTONE_1_AUDIT.md.

Forward SBINN (200k iterations, learning rate halved every 50k; 43 min on CPU). Relative L2 error at 18,191 unseen interior times: Ip 1.8e-4, Ii 8.7e-5, G 1.3e-4, h1 1.4e-4, h2 1.3e-4, h3 1.5e-4. These are interpolation errors inside the training window, not extrapolation; they equal the errors at the collocation points, so there is no overfitting. The largest pointwise error is in G at the meal kink t = 300 min (79 mg). x(0) is exact by construction.

Limitation shown honestly. Outside the training window (1799 to 2000 min) the forward network fails: 17% (G) to 55% (Ip) relative L2. The network is not a forecaster; forecasting later uses the ODE with inferred parameters.

Residuals away from meals are 0.07% to 0.21% of the RMS right-hand side. A 2,000-iteration replay is bitwise reproducible.

LaTeX source

\[
\mathrm{rtol}=10^{-13},\quad\mathrm{atol}=\mathrm{rtol}\,(100,100,10^4,100,100,100)
\]

\[
\varepsilon_s=\frac{\lVert\hat x_s-x_s\rVert_2}{\lVert x_s\rVert_2}
\]

## Slide 7

What is shown. Relative error of each Test 1 parameter after the locked protocol (10k + 600k iterations) for runs A to D, with the paper's Table 5 Test 1 values as open circles. Test 2 (run D) also infers Vp, Vi, Vg, which are off by 11.4%, 25.2% and 6.0% (not plotted).

Numbers (results/validation/inverse/run_summary.csv, parameter_comparison.csv). Median relative error: A 3.1% (centred start, 16 of 17 at the truth), B 4.4% (from 40.1% initially), C 6.4% (from 24.0%), D 8.6% (Test 2). Paper Test 1: 5.2% median from Table 5. Parameters within 10%: A 16/17, B 13/17, C 10/17, D 11/20; paper 12/17. tp sits at its upper search bound in C and D.

C2. 34.7 to 35.7 in every run, about 76% below 144; the paper's own estimates are also low (52.6 in Test 1, 44.9 in Test 2).

Initialization. Run A started 16 of 17 parameters exactly at the truth and training still moved every one of them, C2 by −76%. The true parameter vector is not a stationary point of this finite training run, so A is not evidence of recovery.

Interpretation caveat, important. These are documented reproduction-variant results at a fixed iteration budget, not converged estimates: the next slide shows the parameters were still moving.

LaTeX source

\[
e_j=\frac{|\hat\theta_j-\theta_j^\ast|}{\theta_j^\ast}
\]

## Slide 8

Left panel. Largest relative change of any parameter over a sliding 50k-iteration window (parameter history logged every 1,000 iterations). At 600k: A 7.1% (tp), B 9.5% (tp), C 5.8% (Rm), D 12.5% (ti); 6 to 12 parameters were still changing by more than 1% per 50k. Source: results/validation/identifiability/convergence_600k/.

Right panel. The weighted total loss of run B over the same iterations. It jitters by a factor of about 3 from one logged point to the next because Adam at a constant learning rate keeps the network oscillating. Fitted 50k trends were −11% to −41% across runs but not distinguishable from zero. A flat-looking loss was therefore not evidence of converged parameters.

Criterion fixed in advance (21:08 on 17 Nov, before any extension code existed). Converged if (PC) the largest relative parameter change over 50k iterations is at most 1%, and (OC, GC) the 95% confidence intervals of the log-linear trends of the total loss and of the glucose loss contain zero. 1% is an order of magnitude below the observed drift and below the 10% scale used to judge recovery.

Extension rule. Only run B, 600k to 700k; a second block to 800k (the approved maximum) only if the drift fell to 70% or less, or at least 3 fewer parameters exceeded 1%. Block 1 gave 2.56% (ratio 0.27) and 12 → 7 parameters, so block 2 ran. At 800k: 0.87%, 0 parameters above 1%: converged by the criterion. Gradient norms oscillated throughout and were not usable as a convergence signal.

Here n counts joint training iterations. The slopes are least-squares estimates from the log total and log glucose losses against iteration over the same window. Each 95% confidence interval must include zero.

LaTeX source

\[
\Delta(n)=\max_j\frac{|\theta_j^{(n)}-\theta_j^{(n-50\,000)}|}{|\theta_j^{(n)}|}\le0.01
\]

\[
0\in\mathrm{CI}_{95\%}(b_{\mathrm{total}})\cap\mathrm{CI}_{95\%}(b_{\mathrm{data}})
\]

## Slide 9

Controlled extension. Run B was continued from its final 600k checkpoint with identical learning rate, loss weights, architecture, bounds, data and seed; a fingerprint check enforces this. The resume mechanism was validated as bitwise identical to uninterrupted training. The 600k and 700k checkpoints are preserved and their SHA-256 hashes re-verified. Only run B was extended; runs A, C and D remain at 600k and unconverged, so nothing here generalises to them or to Test 2.

Left. Parameter paths divided by the truth over 0 to 800k: tp, E, ti, C4 and U0 converge to 1; C2 stays at 0.24.

Right. Relative error per parameter at 600k and 800k. At 800k 16 of 17 are within 2.8% (the largest of these is C4 at 2.8%), median 0.7%; C2 is −75.9% at both points (34.73 → 34.65).

Other effects (results/validation/identifiability/extension_eval/). Latent-state error (max relative L2 at unseen times, Ip) 3.7e-2 → 7.8e-3; ODE residual (max normalised RMS with inferred parameters) 4.6e-3 → 3.1e-3; forecast glucose error after the unseen meal 4.9e-3 → 7.8e-4. The glucose fit itself did not improve (0.70 → 0.65 mg RMSE at the observations), because it was already at the level set by the network's oscillation.

Message. Most of the 600k parameter error was an optimization limitation, not an identifiability limitation. Accurate glucose fitting at 600k did not mean accurate parameters.

LaTeX source

\[
\Delta\colon\ 9.5\%\to 2.6\%\to 0.87\%
\]

## Slide 10

Left. Local sensitivity of the 362 glucose observations to each parameter at the true parameter vector, in log-parameter coordinates (a column of the sensitivity matrix S_ij = ∂G(t_i)/∂ln θ_j / G_ref, RMS over observations). Derivatives by complex step through the full DOP853 solution, validated against central finite differences (max relative difference 9.7e-7). C2: 1.7e-3, 39 times below the next parameter (E, 0.066).

Rank statement. With glucose only, the sensitivity matrix has full numerical rank 17 at the truth (tolerance 1e-6 times the largest singular value, set by the derivative accuracy); condition number 2.5e4; rank 15 at a 1e-3 tolerance. The weakest singular direction is essentially the C2 axis. So C2 is locally identifiable in principle from noise-free data, but weakly.

Right. The deficit 1 − f2/Ub = exp(−G/(C2 Vg)) along the true trajectory. At C2 = 144 it is at most 3.2e-3 (f2 ≥ 0.99683 Ub); at the inferred C2 = 35 it is below about 1e-10. Lowering C2 can remove at most 0.23 mg/min of uptake, 0.027% of G.

C2 perturbation, all other parameters at the truth, same x(0) and meals. Changing C2 alone to any value between 28.8 and 72 changes G by 2.7e-4 relative L2, and the five unobserved states by similar amounts; raising C2 to 259 changes G by 4.1e-3. The data constrain C2 from above, not from below.

Observation configurations. x(0) has zero parameter sensitivity, so it is not counted as information. Imposing x(1799) exactly fixes 6 parameter combinations and improves the conditioning of the remaining space from 2.5e4 to 1.8e3, but leaves the C2 direction unchanged.

Classification. Practical (weak) identifiability limitation for this experimental design. Not proven structural non-identifiability: no global or structural test was performed.

G_ref is the RMS of true glucose on the training window. The singular values are ordered from largest to smallest. The cutoff is relative to the largest singular value.

LaTeX source

\[
S_{ij}=\frac{1}{\sqrt{362}\,G_{\mathrm{ref}}}\frac{\partial G(t_i;\boldsymbol\theta)}{\partial\ln\theta_j}
\]

\[
\#\{m:\sigma_m>10^{-6}\sigma_1\}=17,\quad\sigma_1/\sigma_{17}\approx2.5\times10^4
\]

\[
u=G/(C_2V_g),\quad\partial f_2/\partial\ln C_2=-U_bu e^{-u}
\]

## Slide 11

Method. For each fixed value of C2 or tp, the other 16 parameters are re-fitted by bounded nonlinear least squares in log coordinates with the exact ODE solver (not the SBINN). The objective is the glucose RMSE at the 362 observation times. Two configurations: glucose only, and glucose plus the terminal state x(1799) imposed through heavily weighted residuals. Two starts per point (truth and the SBINN estimate); the better one is plotted. The data are synthetic and noise-free, so no confidence intervals are reported.

C2. Single minimum at the truth (6.2e-5 mg, limited by fit tolerance). For every C2 from the lower bound 28.8 up to 72 the profile is flat at 0.164 mg (0.219 mg with x(1799)); it rises to 1.17 mg at the upper bound. The compensation is small: Ub −0.7%, tp +0.55%. The plateau (0.16 to 0.22 mg) is smaller than the SBINN's own glucose misfit, which fluctuates between 0.65 and 1.0 mg between checkpoints; the network gets no signal to move C2 back.

tp. Sharp single minimum at the truth: 1.6 to 2.5 mg at ±0.5, 9 to 12 mg at the bounds. Imposing x(1799) steepens the profile 1.7 to 2.8 times. The run-B estimate at 600k (tp = 6.71) was not an alternative explanation of the data: re-simulating those parameters with the ODE misfits glucose by 11.0 mg. Its error was optimization, not identifiability.

Caution. 27 of 34 fits with the terminal state stopped at the 60-evaluation cap (hollow markers). Those values are upper bounds and should be read with care. The grids are coarse (8 and 9 points); the V shape between grid points is interpolation. In the glucose-only tp profile, C2 and ti hit their search bounds as compensators.

At each fixed q=c, the profile uses the better of two bounded local fits of the remaining parameters. The ordinate is glucose RMSE. The additional terminal-state rows in the second configuration use a finite penalty.

LaTeX source

\[
P_q(c)=\left(\frac{1}{362}\sum_{i=1}^{362}[G(t_i;\hat{\boldsymbol\theta}_q(c))-G_i^{\mathrm{obs}}]^2\right)^{1/2},\quad q\in\{C_2,t_p\}
\]

## Slide 12

Left and middle (run B at 800k). The SBINN reconstruction against the reference on [0, 1799] min. Ip is never observed in the interior: relative L2 7.8e-3 at the 18,191 unseen interior times. All five latent states: 4.1e-3 (Ii) to 7.8e-3 (Ip). Glucose, sampled at 362 times: 1.3e-4. Unseen times are inside the training window (interpolation, not extrapolation). Black squares mark the known x(0) and x(1799).

Right (physics-based forecast). The ODE is integrated from the known true state x(1799) with each run's inferred parameters and the prescribed future input, including a 100 g meal at t = 2000 min that was never used in training. The network itself is not used beyond 1799 min. Glucose relative L2 after the meal: 4.9e-3 with the 600k parameters, 7.8e-4 with the 800k parameters (max error 171 mg and 27 mg at a peak of about 22,400 mg). Worst state after the meal: 2.6e-2 (600k), 5.8e-3 (800k).

What this does and does not show. Good glucose fitting and forecasting coexist with a 76% error in C2, because C2 barely affects the trajectories. Accurate glucose reconstruction is therefore not proof of accurate physiological parameters.

LaTeX source

\[
\mathbf x(1799),\quad (t_j,m_j)=(2000\ \mathrm{min},100\ \mathrm g)
\]

## Slide 13

1. Runs lost to machine reboots. The first inverse runs died at 550k and 380k iterations with no checkpoint. Fix: atomic, SHA-256-verified checkpoints every 5,000 iterations; resume was shown to be bitwise identical to uninterrupted training (also after SIGKILL and after corrupting the newest checkpoint). The restarted runs reproduced every printed value of the interrupted logs.

2. Ambiguous reference. The paper, its supplement and the public code differ: data-only steps (2,000 vs 10,000), observation count (360 vs 600 in two figure captions), network depth wording, k bounds. The code accompanies a 2023 book chapter and is not verified as the 2020 code. Fix: a protocol locked before launch that labels each choice (matches code, matches paper, assumption).

3. Initialization at the answer. Centring at the range centre puts 15 to 16 of 17 parameters at the truth. Fix: random initializations, and run A reported as a replication benchmark only.

4. Misleading loss curves. A stable loss hid 5.8 to 12.5% parameter drift. Fix: a parameter-drift criterion fixed before extending training, and an extension rule with an approved maximum.

5. Weak parameter sensitivity. Fix: complex-step local sensitivities (validated against finite differences), a C2 perturbation study and profile re-optimization to separate optimization from identifiability.

6. Unstable environment. iCloud repeatedly hid the virtual environment's package files. Fix: an isolated environment outside the synced folder, shown bitwise equivalent to the original (training replays, resume, checkpoint predictions).

The complex step perturbs one parameter at a time in log coordinates, with all other parameters fixed.

LaTeX source

\[
\frac{\partial\mathbf x}{\partial\ln\theta_j}\approx\frac{\operatorname{Im}\mathbf x(\theta_j e^{\mathrm i h})}{h},\quad h=10^{-20}
\]

## Slide 14

Conclusions.
(1) The SBINN reconstructs all six states, including five that are never observed in the interior: relative L2 about 1e-4 in the forward problem and 4e-3 to 8e-3 for the latent states in the converged inverse run.
(2) At the locked 600k iterations, parameter errors mostly reflected incomplete optimization. Extending run B to 800k under a pre-registered criterion brought 16 of 17 parameters within 2.8% of the truth.
(3) C2 is practically (weakly) identifiable under this design: glucose is almost insensitive to it because f2 is saturated, its profile is flat below the truth, and it converged to a wrong value. This is not proven structural non-identifiability.

Limitations. Synthetic, noise-free data. The full six-dimensional state is known at t = 0 and t = 1799. Only run B was extended; one seed per configuration. Local sensitivities and two coarse profiles; terminal-state profile points partly incompletely optimized. Reference code is a 2023 version, not verified as the 2020 code.

Next steps. Add realistic glucose noise and sparser sampling; drop the terminal state (initial-state-only inverse problem); extend A, C, D and Test 2 under the same criterion with more seeds; test learning-rate decay or L-BFGS to shorten convergence; design meal inputs that drive glucose toward the knee of f2 to make C2 informative; apply a global structural identifiability tool (for example SIAN).

LaTeX source

\[
C_2\approx34.65,\quad C_2^\ast=144
\]

## Slide 15

References 1, 2, 5 and 6 were checked against the bibliography of reference 1. Reference 3 and 4 identify the authors' public code and the book chapter it accompanies (title of the chapter not reproduced here). References 7 to 9 are standard method references for the solver, complex-step derivatives and the deep-learning framework.

Figure attribution. Every plot in this deck was produced by the author from this project's own saved results with presentation/make_deck_figures.py; presentation/FIGURE_SOURCES.md lists the exact result file behind each figure and number. The model equations are transcribed from S4 Text of reference 1. No figure is reproduced from the paper.
