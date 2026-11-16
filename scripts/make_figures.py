"""Figures and tables for finished runs in results/.

    uv run python scripts/make_figures.py            # every run that has summary.json
    uv run python scripts/make_figures.py inv_t1_center
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sbinn_ultradian.model import (MEAL_Q_ALL, MEAL_T_ALL, NOMINAL, STATE_NAMES,  # noqa: E402
                                   simulate)

# Table 5 of Yazdani et al. (2020). U0/C3 and Um/C3 are converted with C3 = 100.
PAPER_T1 = {"E": 0.209, "tp": 6.58, "ti": 96.6, "td": 11.8, "k": 0.00837, "Rm": 232,
            "a1": 6.56, "C1": 321, "C2": 52.6, "C4": 67.1, "C5": 25.2, "Ub": 68.3,
            "U0": 4.64, "Um": 79.0, "Rg": 182, "alpha": 7.89, "beta": 1.91}
PAPER_T2 = {"Vp": 2.97, "Vi": 9.25, "Vg": 11.3, "E": 0.216, "tp": 6.30, "ti": 136,
            "td": 11.6, "k": 0.00833, "Rm": 198, "a1": 6.48, "C1": 277, "C2": 44.9,
            "C4": 73.9, "C5": 25.6, "Ub": 73.6, "U0": 4.63, "Um": 97.5, "Rg": 182,
            "alpha": 7.94, "beta": 1.85}
UNITS = {"Ip": "mU", "Ii": "mU", "G": "mg", "h1": "mU", "h2": "mU", "h3": "mU"}

plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})
TRUE_C, NN_C, OBS_C = "#222222", "#d1495b", "#00798c"


def load(name):
    d = ROOT / "results" / name
    return (d, json.loads((d / "summary.json").read_text()),
            json.loads((d / "history.json").read_text()), json.loads((d / "config.json").read_text()))


def fig_states(d, cfg):
    t = np.arange(0, 1800, 1.0)
    truth = simulate(t).x
    nn = np.load(d / "nn_prediction.npy")
    obs = np.loadtxt(d / "glucose_observations.csv", delimiter=",", skiprows=1)
    fig, axs = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for i, ax in enumerate(axs.flat):
        ax.plot(t, truth[:, i], color=TRUE_C, lw=1.6, label="ODE solution")
        ax.plot(t, nn[:, i], "--", color=NN_C, lw=1.4, label="SBINN")
        if i == 2 and cfg["problem"] == "inverse":
            ax.plot(obs[:, 0], obs[:, 1], ".", ms=2.5, color=OBS_C, label="observed G")
        ax.set_title(f"{STATE_NAMES[i]} ({UNITS[STATE_NAMES[i]]})")
        for m in MEAL_T_ALL[:3]:
            ax.axvline(m, color="0.85", lw=0.8, zorder=0)
    for ax in axs[1]:
        ax.set_xlabel("t (min)")
    axs[0, 0].legend(frameon=False)
    axs[0, 2].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(d / "states.png")
    plt.close(fig)


def fig_loss(d, hist):
    it = np.array(hist["it"], float)
    stage = np.array(hist["stage"])
    n1 = it[stage == 1].max() if (stage == 1).any() else 0
    x = np.where(stage == 1, it, it + n1)
    ode = np.array(hist["ode"])
    fig, ax = plt.subplots(figsize=(6, 3.4))
    if not np.all(np.isnan(hist["data"])):
        ax.semilogy(x, hist["data"], color=OBS_C, label="data (G, mg$^2$)")
    for i, s in enumerate(STATE_NAMES):
        ax.semilogy(x[stage == 2], ode[stage == 2, i], lw=0.9, label=f"ODE residual {s}")
    if n1:
        ax.axvline(n1, color="0.6", ls=":", lw=1)
    ax.set_xlabel("iteration")
    ax.set_ylabel("mean squared loss")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(d / "loss.png")
    plt.close(fig)


def fig_params(d, hist, summary):
    names = list(summary["params"])
    it = np.array(hist["it"], float)
    stage = np.array(hist["stage"])
    sel = stage == 2
    traj = np.array([[p[n] for n in names] for p in hist["params"]])[sel] / np.array(
        [NOMINAL[n] for n in names])
    cols = 5
    rows = int(np.ceil(len(names) / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(11, 1.7 * rows), sharex=True)
    for j, ax in enumerate(axs.flat):
        if j >= len(names):
            ax.axis("off")
            continue
        ax.plot(it[sel] / 1e3, traj[:, j], color=NN_C, lw=1)
        ax.axhline(1.0, color=TRUE_C, lw=0.8, ls="--")
        ax.set_title(names[j], fontsize=8)
        ax.set_ylim(0, 2)
    fig.supxlabel("iteration (thousands, stage 2)")
    fig.supylabel("inferred / nominal")
    fig.tight_layout()
    fig.savefig(d / "params.png")
    plt.close(fig)


def fig_forecast(d):
    t = np.arange(0, 3000, 1.0)
    truth = simulate(t, meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL).x
    fc = np.load(d / "forecast_inferred.npy")
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.2))
    for ax, i in zip(axs, (2, 0)):
        ax.plot(t, truth[:, i], color=TRUE_C, lw=1.6, label="truth")
        ax.plot(t, fc[:, i], "--", color=NN_C, lw=1.4, label="ODE with inferred parameters")
        ax.axvspan(1800, 3000, color="0.93", zorder=0)
        ax.text(1830, ax.get_ylim()[1] * 0.97, "forecast", va="top", fontsize=8, color="0.4")
        ax.set_title(f"{STATE_NAMES[i]} ({UNITS[STATE_NAMES[i]]})")
        ax.set_xlabel("t (min)")
    axs[0].legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(d / "forecast.png")
    plt.close(fig)


def table(summary, cfg):
    paper = PAPER_T1 if cfg.get("params") == "test1" else PAPER_T2
    lines = ["| Parameter | Nominal | Inferred (this work) | Rel. error | Paper Table 5 |",
             "|---|---|---|---|---|"]
    for n, v in summary["params"].items():
        lines.append(f"| {n} | {v['nominal']:.4g} | {v['inferred']:.4g} | "
                     f"{100 * v['rel_err']:.1f}% | {paper.get(n, float('nan')):.4g} |")
    return "\n".join(lines)


def main(names):
    for name in names:
        d, summary, hist, cfg = load(name)
        fig_states(d, cfg)
        fig_loss(d, hist)
        if "params" in summary:
            fig_params(d, hist, summary)
            fig_forecast(d)
            (d / "params_table.md").write_text(table(summary, cfg) + "\n")
        print("figures written for", name)


if __name__ == "__main__":
    args = sys.argv[1:] or sorted(p.parent.name for p in (ROOT / "results").glob("*/summary.json"))
    main(args)
