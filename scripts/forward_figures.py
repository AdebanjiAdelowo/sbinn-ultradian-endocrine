"""Figures for scripts/validate_forward.py (PNG + vector PDF). Palette: validated categorical
slots in fixed order (dataviz reference palette); the numerical reference is drawn in primary ink."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from sbinn_ultradian.evaluation import COLLOCATION, RATE_UNITS, STATE_UNITS, predict  # noqa: E402
from sbinn_ultradian.model import MEAL_T_TRAIN, STATE_NAMES  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
S1, S2, S3, S4, S5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
LABEL = {"Ip": r"$I_p$", "Ii": r"$I_i$", "G": r"$G$", "h1": r"$h_1$", "h2": r"$h_2$", "h3": r"$h_3$"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "axes.labelsize": 9, "legend.fontsize": 8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "lines.linewidth": 1.6, "pdf.fonttype": 42,
})


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def meal_lines(ax):
    for tj in MEAL_T_TRAIN:
        ax.axvline(tj, color=INK2, lw=0.7, ls=":", zorder=0)


def fig_states(folder, model, t, ref):
    xh = predict(model, t)
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True)
    for i, ax in enumerate(axs.flat):
        ax.plot(t, ref[:, i], color=INK, lw=2.0, label="numerical reference (DOP853)")
        ax.plot(t, xh[:, i], color=S1, lw=1.4, ls=(0, (4, 2)), label="forward SBINN")
        meal_lines(ax)
        ax.set_title(f"{LABEL[STATE_NAMES[i]]}  [{STATE_UNITS[i]}]")
    for ax in axs[1]:
        ax.set_xlabel("time t [min]")
    axs[0, 0].legend(loc="upper left", frameon=False)
    fig.suptitle("Forward problem: SBINN vs numerical reference (dotted lines: meals)", y=1.0)
    fig.tight_layout()
    save(fig, folder, "fig1_states_reference_vs_sbinn")


def fig_pointwise_error(folder, model, t, ref):
    e = np.abs(predict(model, t) - ref)
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True)
    for i, ax in enumerate(axs.flat):
        ax.semilogy(t, np.maximum(e[:, i], 1e-6), color=S1, lw=0.9)
        meal_lines(ax)
        ax.set_title(f"|error| in {LABEL[STATE_NAMES[i]]}  [{STATE_UNITS[i]}]")
    for ax in axs[1]:
        ax.set_xlabel("time t [min]")
    fig.suptitle("Pointwise absolute error on the dense grid (dt = 0.1 min, includes unseen times; values floored at 1e-6 for the log axis)", y=1.0)
    fig.tight_layout()
    save(fig, folder, "fig2_pointwise_abs_error")


def fig_error_by_subset(folder, metrics):
    subsets = [("collocation", "collocation times (t = 0, 1, ..., 1799)", S1),
               ("unseen_interior", "unseen interior times", S2),
               ("unseen_near_meals", "unseen, meal windows [t_j - 30, t_j + 60]", S3),
               ("unseen_away_from_meals", "unseen, away from meal windows", S4),
               ("temporal_extrapolation_1799_2000", "extrapolation 1799 < t < 2000", S5)]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    y = np.arange(len(STATE_NAMES))
    for k, (key, lab, c) in enumerate(subsets):
        v = np.array(metrics[key]["rel_l2"])
        ax.scatter(v, y + (k - 2) * 0.13, s=40, color=c, label=lab, zorder=3,
                   edgecolors="white", linewidths=1.0)
    ax.set_xscale("log")
    ax.set_yticks(y, [LABEL[s] for s in STATE_NAMES])
    ax.invert_yaxis()
    ax.set_xlabel(r"relative $L^2$ error  $\|\hat x - x\|_2 / \|x\|_2$")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Relative error by evaluation subset")
    fig.tight_layout()
    save(fig, folder, "fig3_error_by_subset")


def fig_residuals(folder, groups):
    t_a, r_a = groups["unseen_away_from_meal_jumps"]
    t_m, r_m = groups["unseen_within_1min_of_meal"]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True)
    for i, ax in enumerate(axs.flat):
        ax.semilogy(t_a, np.maximum(np.abs(r_a[:, i]), 1e-7), ".", ms=1.0, color=S1,
                    label="unseen, |t - t_j| > 1 min")
        ax.semilogy(t_m, np.maximum(np.abs(r_m[:, i]), 1e-7), ".", ms=2.5, color=S2,
                    label="unseen, |t - t_j| <= 1 min")
        meal_lines(ax)
        ax.set_title(f"|residual| eq. {LABEL[STATE_NAMES[i]]}  [{RATE_UNITS[i]}]")
    for ax in axs[1]:
        ax.set_xlabel("time t [min]")
    fig.legend(*axs[0, 0].get_legend_handles_labels(), frameon=False, markerscale=6,
               loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle(r"ODE residual $|d\hat x/dt - f(\hat x, t)|$ at unseen times (physical units)", y=1.0)
    fig.tight_layout()
    save(fig, folder, "fig4_ode_residuals")


def fig_solver(folder, records):
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for m, c in (("DOP853", S1), ("Radau", S2), ("LSODA", S3)):
        for seg, ls, mk in ((True, "-", "o"), (False, "--", "s")):
            rr = [r for r in records if r["method"] == m and r["segmented"] == seg]
            rt = [r["rtol"] for r in rr]
            er = [max(r["max_rel_err"], 1e-16) for r in rr]
            nf = [r["nfev"] for r in rr]
            lab = f"{m}, {'restart at meals' if seg else 'no restart'}"
            axs[0].loglog(rt, er, ls=ls, marker=mk, ms=5, color=c, label=lab)
            axs[1].loglog(nf, er, ls=ls, marker=mk, ms=5, color=c, label=lab)
    axs[0].plot([1e-12, 1e-3], [1e-12, 1e-3], color=INK2, lw=0.8, ls=":", label="error = rtol")
    axs[0].set_xlabel("relative tolerance rtol  (atol = rtol x state scale)")
    axs[0].set_ylabel("max relative error vs reference\n(DOP853, rtol = 1e-13)")
    axs[0].invert_xaxis()
    axs[1].set_xlabel("right-hand-side evaluations")
    axs[0].set_title("Tolerance refinement")
    axs[1].set_title("Work vs precision")
    axs[1].legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, folder, "fig5_solver_convergence")


def fig_meals(folder, model, t, ref):
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 4.8), sharex="col",
                            gridspec_kw={"height_ratios": [2, 1]})
    for j, tj in enumerate(MEAL_T_TRAIN):
        sel = (t >= tj - 30) & (t <= tj + 60)
        tt = t[sel]
        xh = predict(model, tt)
        axs[0, j].plot(tt, ref[sel, 2], color=INK, lw=2.0, label="reference")
        axs[0, j].plot(tt, xh[:, 2], color=S1, lw=1.4, ls=(0, (4, 2)), label="SBINN")
        axs[1, j].semilogy(tt, np.maximum(np.abs(xh[:, 2] - ref[sel, 2]), 1e-4), color=S1, lw=1.0)
        on = np.isin(np.round(tt, 6), COLLOCATION)
        axs[1, j].semilogy(tt[on], np.maximum(np.abs(xh[on, 2] - ref[sel, 2][on]), 1e-4), "o",
                           ms=2.5, color=S2, label="collocation times")
        for ax in axs[:, j]:
            ax.axvline(tj, color=INK2, lw=0.7, ls=":")
        axs[0, j].set_title(f"meal at t = {tj:.0f} min")
        axs[1, j].set_xlabel("time t [min]")
    axs[0, 0].set_ylabel(r"$G$ [mg]")
    axs[1, 0].set_ylabel(r"$|\hat G - G|$ [mg]")
    axs[0, 0].legend(frameon=False)
    axs[1, 0].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, folder, "fig6_meal_windows_glucose")


def fig_resid_vs_error(folder, link):
    fig, axs = plt.subplots(2, 3, figsize=(10.0, 5.6))
    for i, ax in enumerate(axs.flat):
        d = link[STATE_NAMES[i]]
        ax.loglog(d["bin_rms_residual"], d["bin_rms_error"], "o", ms=4, color=S1,
                  markeredgecolor="white", markeredgewidth=0.8)
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{LABEL[STATE_NAMES[i]]}: Spearman rho = {d['spearman_local']:.2f}")
        ax.set_xlabel(f"bin RMS residual [{RATE_UNITS[i]}]")
        ax.set_ylabel(f"bin RMS error [{STATE_UNITS[i]}]")
    fig.suptitle("30-min bins, unseen times away from meal jumps", y=1.0)
    fig.tight_layout()
    save(fig, folder, "fig7_residual_vs_error")


def make_all(folder, model, sets, t, ref, records, groups, link, edges):
    import json
    metrics = json.loads((folder.parent / "validation_summary.json").read_text())["metrics"]
    fig_states(folder, model, t, ref)
    fig_pointwise_error(folder, model, t, ref)
    fig_error_by_subset(folder, metrics)
    fig_residuals(folder, groups)
    fig_solver(folder, records)
    fig_meals(folder, model, t, ref)
    fig_resid_vs_error(folder, link)
