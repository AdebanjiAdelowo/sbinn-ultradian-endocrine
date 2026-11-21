# Figure sources

This attribution was reconstructed from the recovered deck, its notes, the embedded image names, and the saved repository evidence. The seven research plot images are the original embedded assets.

| Slide | Embedded plot | Saved evidence | Related plotting code |
|---|---|---|---|
| 6 | Forward SBINN and reference trajectories | `results/forward_ic/`, `results/validation/forward/metrics.csv` | `scripts/forward_figures.py` |
| 7 | Relative parameter errors at 600k | `results/validation/inverse/parameter_comparison.csv` | `scripts/inverse_figures.py` |
| 8 | Parameter drift and run B loss | `results/validation/identifiability/convergence_{600k,700k,800k}/`, run B training histories | `scripts/convergence_diagnostics.py`, `scripts/identifiability_figures.py` |
| 9 | Extended parameter paths and errors | `results/validation/identifiability/extension_eval/parameter_comparison.csv`, `results/validation/identifiability/convergence_800k/` | `scripts/identifiability_figures.py`, `scripts/inverse_figures.py` |
| 10 | Glucose sensitivity and uptake saturation | `results/validation/identifiability/sensitivity/`, `results/validation/identifiability/c2/` | `scripts/sensitivity_analysis.py`, `scripts/c2_investigation.py`, `scripts/identifiability_figures.py` |
| 11 | Profiles for C₂ and tₚ | `results/validation/identifiability/profiles/profiles.csv` | `scripts/profile_analysis.py`, `scripts/identifiability_figures.py` |
| 12 | State reconstruction and ODE forecast | `results/validation/identifiability/extension_eval/{state_metrics,forecast_metrics}.csv` | `scripts/evaluate_inverse.py`, `scripts/inverse_figures.py` |

The equations on slides 3 and 4 were typeset from `EQUATIONS.tex`. Slide 3 follows Equation S6 and the uptake and meal definitions in the supplement to Yazdani et al. (2020). Slide 4 follows the implemented PyTorch model and training objectives.
