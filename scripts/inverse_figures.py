"""Figures for scripts/evaluate_inverse.py (PNG + vector PDF)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402

from sbinn_ultradian.evaluation import STATE_UNITS, T_END  # noqa: E402
from sbinn_ultradian.model import MEAL_T_ALL, MEAL_T_TRAIN, NOMINAL, STATE_NAMES  # noqa: E402
from sbinn_ultradian.sbinn import param_range  # noqa: E402

INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
COL = {"A": "#2a78d6", "B": "#eb6834", "C": "#1baf7a", "D": "#eda100",
       "B600": "#eb6834", "B700": "#e87ba4", "B800": "#6250d6"}
DESC = {"A": "A: Test 1, centred init", "B": "B: Test 1, random init s0",
        "C": "C: Test 1, random init s1", "D": "D: Test 2, random init s0",
        "B600": "B at 600k", "B700": "B at 700k", "B800": "B at 800k"}
LABEL = {"Ip": r"$I_p$", "Ii": r"$I_i$", "G": r"$G$", "h1": r"$h_1$", "h2": r"$h_2$", "h3": r"$h_3$"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
    "legend.fontsize": 8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 1.6, "pdf.fonttype": 42,
})


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", bbox_inches="tight")
    fig.savefig(folder / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def meal_lines(ax, meals=MEAL_T_TRAIN):
    for tj in meals:
        ax.axvline(tj, color=INK2, lw=0.7, ls=":", zorder=0)


def fig_states(folder, key, s, t, ref):
    xs = s["nn_full"]
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.2), sharex=True)
    for i, ax in enumerate(axs.flat):
        ax.plot(t, ref[:, i], color=INK, lw=2.0, label="numerical reference")
        ax.plot(t, xs[:, i], color=COL[key], lw=1.4, ls=(0, (4, 2)), label="SBINN reconstruction")
        if STATE_NAMES[i] == "G":
            ax.plot(s["obs"][:, 0], s["obs"][:, 1], "o", ms=2.2, color=INK2, alpha=0.7,
                    label="glucose observations (362)", zorder=1)
        else:
            ax.plot([0, T_END], [ref[0, i], ref[-1, i]], "s", ms=5, color=INK2,
                    label="known x(0), x(1799)")
        meal_lines(ax)
        role = "observed" if STATE_NAMES[i] == "G" else "latent (not observed)"
        ax.set_title(f"{LABEL[STATE_NAMES[i]]} [{STATE_UNITS[i]}], {role}")
    for ax in axs[1]:
        ax.set_xlabel("time t [min]")
    h0, l0 = axs[0, 0].get_legend_handles_labels()
    h2, l2 = axs[0, 2].get_legend_handles_labels()
    fig.legend(h0 + h2[2:], l0 + l2[2:], frameon=False, loc="lower center", ncol=4,
               bbox_to_anchor=(0.5, -0.03))
    fig.suptitle(f"{DESC[key]}: reconstructed trajectories", y=1.0)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    save(fig, folder, f"fig1{key}_states_{s['name']}")


def fig_params(folder, store):
    keys = list(store)
    names = list(dict.fromkeys(n for k in keys for n in store[k]["inferred"]))
    fig, ax = plt.subplots(figsize=(11, 4.4))
    x = np.arange(len(names))
    lo = np.array([param_range(n)[0] / NOMINAL[n] for n in names])
    hi = np.array([param_range(n)[1] / NOMINAL[n] for n in names])
    ax.bar(x, hi - lo, bottom=lo, width=0.8, color="#f0efec", edgecolor="none", zorder=0,
           label="search range")
    ax.axhline(1.0, color=INK, lw=1.0, label="ground truth")
    off = np.linspace(-0.27, 0.27, len(keys))
    for o, k in zip(off, keys):
        s = store[k]
        xi = [i for i, n in enumerate(names) if n in s["inferred"]]
        ini = [s["initial"][names[i]] / NOMINAL[names[i]] for i in xi]
        fin = [s["inferred"][names[i]] / NOMINAL[names[i]] for i in xi]
        ax.scatter(np.array(xi) + o, ini, s=26, facecolors="none", edgecolors=COL[k], lw=1.2, zorder=3)
        ax.scatter(np.array(xi) + o, fin, s=34, color=COL[k], edgecolors="white", lw=0.8, zorder=4,
                   label=f"{DESC[k]} (hollow: initial, filled: inferred)")
    ax.set_xticks(x, names, rotation=0)
    ax.set_ylabel("value / ground truth")
    ax.set_ylim(0, 2)
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Initial, true and inferred parameters (normalised by the true value)")
    fig.tight_layout()
    save(fig, folder, "fig2_parameters_initial_true_inferred")


def fig_param_errors(folder, store):
    keys = list(store)
    names = list(dict.fromkeys(n for k in keys for n in store[k]["inferred"]))
    fig, ax = plt.subplots(figsize=(11, 4.0))
    x = np.arange(len(names))
    off = np.linspace(-0.27, 0.27, len(keys))
    for o, k in zip(off, keys):
        s = store[k]
        xi = [i for i, n in enumerate(names) if n in s["inferred"]]
        e = [abs(s["inferred"][names[i]] / NOMINAL[names[i]] - 1) * 100 for i in xi]
        e0 = [abs(s["initial"][names[i]] / NOMINAL[names[i]] - 1) * 100 for i in xi]
        ax.scatter(np.array(xi) + o, np.maximum(e0, 1e-3), marker="_", s=60, color=COL[k], lw=1.5)
        ax.scatter(np.array(xi) + o, np.maximum(e, 1e-3), s=30, color=COL[k], edgecolors="white",
                   lw=0.8, label=DESC[k], zorder=3)
    ax.set_yscale("log")
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks(x, names)
    ax.set_ylabel("relative error [%]  (dot: inferred, dash: initial)")
    ax.legend(frameon=False, loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title("Parameter estimation error vs initialisation error")
    fig.tight_layout()
    save(fig, folder, "fig3_parameter_errors")


def fig_param_evolution(folder, store):
    names = list(dict.fromkeys(n for k in store for n in store[k]["inferred"]))
    cols = 5
    rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(12, 2.0 * rows), sharex=True)
    for j, ax in enumerate(axs.flat):
        if j >= len(names):
            ax.axis("off")
            continue
        n = names[j]
        lo, hi = param_range(n)
        ax.axhspan(lo / NOMINAL[n], hi / NOMINAL[n], color="#f0efec", zorder=0)
        ax.axhline(1.0, color=INK, lw=0.8)
        for k, s in store.items():
            h = s["hist"]
            st = np.array(h["stage"])
            it = np.array(h["it"])[st == 2] / 1e3
            if n in s["inferred"]:
                v = np.array([p[n] for p in h["params"]])[st == 2] / NOMINAL[n]
                ax.plot(it, v, color=COL[k], lw=1.1)
        ax.set_title(n, fontsize=9)
        ax.set_ylim(0, 2)
    for ax in axs[-1]:
        ax.set_xlabel("stage-2 iteration [k]")
    handles = [plt.Line2D([], [], color=COL[k], label=DESC[k]) for k in store]
    fig.legend(handles=handles, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("Parameter evolution during joint training (value / ground truth; band: search range)", y=1.0)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    save(fig, folder, "fig4_parameter_evolution")


def fig_loss(folder, store):
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
    for k, s in store.items():
        h = s["hist"]
        st = np.array(h["stage"])
        it = np.array(h["it"], float)
        n1 = it[st == 1].max() if (st == 1).any() else 0
        x = np.where(st == 1, it, it + n1) / 1e3
        axs[0].semilogy(x, h["data"], color=COL[k], lw=1.0, label=DESC[k])
        w = np.array([1, 1, 1e-2, 1, 1, 1])
        ode = (np.array(h["ode"]) * w).sum(1)
        axs[1].semilogy(x[st == 2], ode[st == 2], color=COL[k], lw=1.0, label=DESC[k])
    axs[0].set_title(r"glucose data loss  mean$(\hat G - G_{obs})^2$  [mg$^2$]")
    axs[1].set_title(r"weighted ODE loss  $\sum_s w_s$ mean$(r_s^2)$")
    for ax in axs:
        ax.set_xlabel("iteration [k] (stage 1: first 10k)")
        ax.axvline(10, color=INK2, lw=0.7, ls=":")
    axs[1].legend(frameon=False)
    fig.tight_layout()
    save(fig, folder, "fig5_loss_convergence")


def fig_init_compare(folder, store, t, ref):
    keys = [k for k in ("A", "B", "C") if k in store]
    if not keys:
        return
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.0), sharex=True)
    for i, ax in enumerate(axs.flat):
        for k in keys:
            ax.semilogy(t, np.maximum(np.abs(store[k]["nn_full"][:, i] - ref[:, i]), 1e-5),
                        color=COL[k], lw=0.8, label=DESC[k])
        meal_lines(ax)
        ax.set_title(f"|error| {LABEL[STATE_NAMES[i]]} [{STATE_UNITS[i]}]")
    for ax in axs[1]:
        ax.set_xlabel("time t [min]")
    axs[0, 0].legend(frameon=False, loc="lower right")
    fig.suptitle("Test 1: centred vs random initialisation, reconstruction error on [0, 1799]", y=1.0)
    fig.tight_layout()
    save(fig, folder, "fig6_centred_vs_random_state_error")


def fig_forecast(folder, store, t_fc, truth_fc):
    fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.0), sharex=True)
    for i, ax in enumerate(axs.flat):
        ax.plot(t_fc, truth_fc[:, i], color=INK, lw=2.0, label="ground truth")
        for k, s in store.items():
            ax.plot(t_fc, s["fc"][:, i], color=COL[k], lw=1.2, ls=(0, (4, 2)), label=DESC[k])
        ax.axvline(2000, color=INK2, lw=0.8, ls=":")
        ax.set_title(f"{LABEL[STATE_NAMES[i]]} [{STATE_UNITS[i]}]")
    for ax in axs[1]:
        ax.set_xlabel("time t [min]")
    axs[0, 2].legend(frameon=False, loc="upper right", fontsize=7)
    fig.suptitle("Physics-based forecast with inferred parameters from the known x(1799); "
                 "meal of 100 g at t = 2000 (dotted)", y=1.0)
    fig.tight_layout()
    save(fig, folder, "fig7_forecast")


def fig_t1_t2(folder, store, t, ref):
    if "B" not in store or "D" not in store:
        return
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.8))
    names = list(store["D"]["inferred"])
    x = np.arange(len(names))
    for o, k in ((-0.15, "B"), (0.15, "D")):
        e = [abs(store[k]["inferred"][n] / NOMINAL[n] - 1) * 100 if n in store[k]["inferred"]
             else np.nan for n in names]
        axs[0].scatter(x + o, e, s=30, color=COL[k], edgecolors="white", lw=0.8, label=DESC[k])
    axs[0].set_yscale("log")
    axs[0].yaxis.set_minor_formatter(NullFormatter())
    axs[0].set_xticks(x, names, rotation=90)
    axs[0].set_ylabel("relative error [%]")
    axs[0].set_title("Parameter error (B: volumes fixed; D: volumes inferred)")
    axs[0].legend(frameon=False)
    for k in ("B", "D"):
        rel = [np.linalg.norm(store[k]["nn_full"][:, i] - ref[:, i]) / np.linalg.norm(ref[:, i])
               for i in range(6)]
        axs[1].plot(range(6), rel, "o-", color=COL[k], label=DESC[k])
    axs[1].set_yscale("log")
    axs[1].set_xticks(range(6), [LABEL[s] for s in STATE_NAMES])
    axs[1].set_ylabel(r"relative $L^2$ error on [0, 1799]")
    axs[1].set_title("State reconstruction")
    fig.tight_layout()
    save(fig, folder, "fig8_test1_vs_test2")


def make_all(folder, store, t, ref, t_fc, truth_fc, t_long, truth_long, paper):
    for k, s in store.items():
        fig_states(folder, k, s, t, ref)
    fig_params(folder, store)
    fig_param_errors(folder, store)
    fig_param_evolution(folder, store)
    fig_loss(folder, store)
    fig_init_compare(folder, store, t, ref)
    fig_forecast(folder, store, t_fc, truth_fc)
    fig_t1_t2(folder, store, t, ref)
