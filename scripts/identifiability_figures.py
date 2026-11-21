"""Figures for Milestone 4 (PNG + vector PDF) into results/validation/identifiability/figures/.

    python scripts/identifiability_figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
from sbinn_ultradian import checkpoint as ck  # noqa: E402
from sbinn_ultradian.model import MEAL_T_ALL, NOMINAL, STATE_NAMES  # noqa: E402
from sbinn_ultradian.sbinn import TEST1_PARAMS, param_range  # noqa: E402

BASE = ROOT / "results" / "validation" / "identifiability"
FIG = BASE / "figures"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C1, C2c, C3, C4, C5 = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
NAMES = list(TEST1_PARAMS)
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
                     "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "lines.linewidth": 1.6, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_trajectories():
    pl = ck.load(ROOT / "runs" / "m4B_ext800k" / "checkpoints" / ck.FINAL)
    h = pl["history"]
    st, it = np.array(h["stage"]), np.array(h["it"])
    sel = st == 2
    x = it[sel] / 1e3
    fig, axs = plt.subplots(4, 5, figsize=(12, 8.4), sharex=True)
    for j, ax in enumerate(axs.flat):
        if j >= len(NAMES):
            ax.axis("off")
            continue
        n = NAMES[j]
        v = np.array([p[n] for p in h["params"]])[sel] / NOMINAL[n]
        lo, hi = param_range(n)
        ax.axhspan(lo / NOMINAL[n], hi / NOMINAL[n], color="#f0efec", zorder=0)
        ax.axhline(1, color=INK, lw=0.8)
        ax.plot(x, v, color=C2c, lw=1.1)
        ax.axvspan(600, 800, color=C1, alpha=0.08, lw=0)
        for m in (600, 700):
            ax.axvline(m, color=INK2, lw=0.7, ls=":")
        ax.set_title(n, fontsize=9)
        ax.set_ylim(0, 2)
    for ax in axs[-1]:
        ax.set_xlabel("stage-2 iteration [k]")
    fig.suptitle("Experiment B: parameters / truth over 0 to 800k (shaded: controlled extension "
                 "600k to 800k; dotted: block boundaries)", y=1.0)
    fig.tight_layout()
    save(fig, "fig1_parameter_trajectories_extension")


def fig_drift_windows():
    rows = list(csv.DictReader(open(BASE / "convergence_800k" / "windows_m4B_ext800k.csv")))
    x = [int(r["it_end"]) / 1e3 for r in rows]
    y = [float(r["max_rel_param_change"]) * 100 for r in rows]
    n = [int(r["n_params_over_1pct"]) for r in rows]
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    axs[0].semilogy(x, y, color=C2c)
    axs[0].axhline(1, color=INK, lw=0.9, ls="--", label="criterion PC: 1%")
    axs[0].axvline(600, color=INK2, lw=0.7, ls=":")
    axs[0].set_ylabel("max |Δθ|/|θ| over 50k [%]")
    axs[0].legend(frameon=False)
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[1].plot(x, n, color=C2c)
    axs[1].axvline(600, color=INK2, lw=0.7, ls=":")
    axs[1].set_ylabel("parameters with > 1% drift per 50k")
    for ax in axs:
        ax.set_xlabel("window end, stage-2 iteration [k]")
    fig.suptitle("Experiment B: parameter drift (convergence criterion PC)", y=1.02)
    fig.tight_layout()
    save(fig, "fig2_parameter_drift_windows")


def load_sens():
    return json.loads((BASE / "sensitivity" / "sensitivity_report.json").read_text())


def fig_singular_values(rep):
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    pts = [(lab, c) for lab, c in (("truth", INK), ("B_600k", C2c), ("B_800k", C1)) if lab in rep["points"]]
    for ax, cfg, key, title in ((axs[0], "A_G_only", "singular_values", "glucose observations only (A)"),
                                (axs[1], "B_hard_terminal", "singular_values_G_in_null_space",
                                 "glucose, x(1799) imposed exactly (B, hard)")):
        for lab, c in pts:
            sv = np.array(rep["points"][lab][cfg][key])
            ax.semilogy(np.arange(1, len(sv) + 1), sv / sv[0], "o-", ms=4, color=c, label=lab)
        ax.axhline(rep["rank_tolerance_rel"], color=INK2, lw=0.8, ls=":", label="rank tolerance 1e-6")
        ax.set_xlabel("index k")
        ax.set_title(title)
    axs[0].set_ylabel(r"$\sigma_k / \sigma_1$")
    axs[1].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    save(fig, "fig3_singular_value_spectrum")


def fig_heatmap(rep):
    p = rep["points"]["truth"]["time_resolved_G"]
    t = np.array(p["t"])
    S = np.abs(np.array(p["dG_dlnTheta_over_Gref"]))
    fig, ax = plt.subplots(figsize=(11, 4.6))
    im = ax.imshow(np.log10(np.maximum(S.T, 1e-8)), aspect="auto", origin="lower", cmap="Blues",
                   extent=(t[0], t[-1], -0.5, len(NAMES) - 0.5), vmin=-6, vmax=0)
    ax.set_yticks(range(len(NAMES)), NAMES)
    ax.grid(False)
    for m in MEAL_T_ALL[:3]:
        ax.axvline(m, color=INK2, lw=0.7, ls=":")
    ax.set_xlabel("time t [min]")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label(r"$\log_{10} |\partial G / \partial \ln\theta_j| \,/\, G_{ref}$")
    ax.set_title("Glucose sensitivity to each parameter over time (at the true parameters)")
    fig.tight_layout()
    save(fig, "fig4_sensitivity_heatmap")


def fig_weak_directions(rep):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    x = np.arange(len(NAMES))
    for ax, cfg, title in ((axs[0], "A_G_only", "glucose only (A), at truth"),
                           (axs[1], "B_hard_terminal", "x(1799) imposed (B, hard), at truth")):
        wd = rep["points"]["truth"][cfg]["weak_directions"]
        for k, (o, c) in enumerate(zip((-0.27, 0, 0.27), (C1, C2c, C3))):
            ax.bar(x + o, [wd[k][n] for n in NAMES], width=0.26, color=c,
                   label=f"weakest {k + 1}" if k else "weakest")
        ax.set_xticks(x, NAMES, rotation=90)
        ax.set_title(title)
        ax.axhline(0, color=INK, lw=0.6)
    axs[0].set_ylabel("component of right singular vector")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig5_weak_singular_directions")


def fig_c2():
    d = np.load(BASE / "c2" / "c2_trajectories.npz")
    t = d["t"]
    grid = [28.8, 35.0, 72.0, 144.0, 200.0, 259.2]
    cols = {28.8: C5, 35.0: C2c, 72.0: C4, 200.0: C3, 259.2: C1}
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    G = np.linspace(8000, 23000, 300)
    for c2 in (35.0, 144.0, 259.2):
        u = G / (c2 * NOMINAL["Vg"])
        axs[0].plot(G, 1 - np.exp(-u), color=INK if c2 == 144 else cols[c2], label=f"C2 = {c2:g}")
    axs[0].set_xlabel("G [mg]")
    axs[0].set_ylabel(r"$f_2 / U_b = 1 - e^{-G/(C_2 V_g)}$")
    axs[0].set_title("Saturation over the observed glucose range")
    axs[0].legend(frameon=False)
    base = d["C2_144.0"]
    for c2 in grid:
        if c2 == 144.0:
            continue
        x = d[f"C2_{c2}"]
        for ax, i in ((axs[1], 2), (axs[2], 0)):
            ax.plot(t, x[:, i] - base[:, i], color=cols[c2], lw=1.0, label=f"C2 = {c2:g}")
    axs[1].set_title(r"$G(t; C_2) - G(t; 144)$ [mg]")
    axs[2].set_title(r"$I_p(t; C_2) - I_p(t; 144)$ [mU]")
    for ax in axs[1:]:
        ax.set_xlabel("time t [min]")
        ax.axvline(1799, color=INK2, lw=0.7, ls=":")
    axs[2].legend(frameon=False, fontsize=7)
    fig.suptitle("C2 perturbations, all other parameters, x(0) and meals at their true values", y=1.03)
    fig.tight_layout()
    save(fig, "fig6_c2_perturbation")


def fig_profiles():
    p = BASE / "profiles" / "profiles.json"
    if not p.exists():
        return
    rep = json.loads(p.read_text())
    for prof, fname, truth in (("C2", "fig7_profile_C2", 144.0), ("tp", "fig8_profile_tp", 6.0)):
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        for cfg, c in (("A", C1), ("B", C2c)):
            rs = [r for r in rep["results"] if r["profile"] == prof and r["config"] == cfg]
            vals = sorted({r["value"] for r in rs})
            best = [min(r["G_rmse_mg"] for r in rs if r["value"] == v) for v in vals]
            ax.plot(vals, np.maximum(best, 1e-6), "o-", color=c, ms=5,
                    label="glucose only (A)" if cfg == "A" else "glucose + x(1799) (B)")
            for start, mk in (("truth", "x"), ("sbinn_B", "+")):
                pts = [(r["value"], r["G_rmse_mg"]) for r in rs if r["start"] == start]
                ax.scatter(*zip(*pts), marker=mk, s=28, color=c, alpha=0.6, lw=1)
        ax.set_yscale("log")
        ax.axvline(truth, color=INK, lw=0.8, ls="--", label="truth")
        lo, hi = param_range(prof)
        ax.axvspan(lo, hi, color="#f0efec", zorder=0)
        if prof == "C2":
            ax.set_xscale("log")
            ax.xaxis.set_minor_formatter(NullFormatter())
            ax.set_xticks(rep["grids"]["C2"], [f"{v:g}" for v in rep["grids"]["C2"]])
        ax.set_xlabel(f"fixed {prof}")
        ax.set_ylabel("re-optimised glucose RMSE [mg]")
        ax.set_title(f"Profile of {prof} (synthetic noise-free data; x: start at truth, +: start at SBINN)")
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout()
        save(fig, fname)


def fig_obs_configs(rep):
    p = rep["points"]["truth"]
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for cfg, key, c, lab in (("A_G_only", "singular_values", C1, "A: glucose only (17 dims)"),
                             ("B_G_plus_terminal_state", "singular_values", C2c,
                              "B soft: + 6 terminal rows, equal weight"),
                             ("B_hard_terminal", "singular_values_G_in_null_space", C3,
                              "B hard: glucose in the 11-dim null space of x(1799)")):
        sv = np.array(p[cfg][key])
        axs[0].semilogy(np.arange(1, len(sv) + 1), sv / sv[0], "o-", ms=4, color=c, label=lab)
    axs[0].set_xlabel("index k")
    axs[0].set_ylabel(r"$\sigma_k / \sigma_1$")
    axs[0].set_title("Singular values at the truth")
    axs[0].legend(frameon=False, fontsize=7)
    x = np.arange(len(NAMES))
    for cfg, o, c in (("A_G_only", -0.2, C1), ("B_G_plus_terminal_state", 0.2, C2c)):
        nrm = p[cfg]["column_norms"]
        axs[1].bar(x + o, [nrm[n] for n in NAMES], width=0.38, color=c)
    axs[1].set_yscale("log")
    axs[1].set_xticks(x, NAMES, rotation=90)
    axs[1].set_ylabel("RMS relative change per unit ln θ")
    axs[1].set_title("Parameter-wise sensitivity norms (blue A, orange B soft)")
    fig.tight_layout()
    save(fig, "fig9_observation_configurations")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    rep = load_sens()
    fig_trajectories()
    fig_drift_windows()
    fig_singular_values(rep)
    fig_heatmap(rep)
    fig_weak_directions(rep)
    fig_c2()
    fig_profiles()
    fig_obs_configs(rep)
    print(sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
