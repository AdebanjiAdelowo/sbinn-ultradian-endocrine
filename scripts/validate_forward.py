"""Milestone 2: validation of the numerical reference and of the completed forward SBINN.

Reads the existing checkpoint runs/forward_ic/final.pt (no training). Writes only to
results/validation/forward/ and never touches results/forward_ic/.

    PYTHONPATH=src .venv/bin/python scripts/validate_forward.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import find_peaks
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sbinn_ultradian.evaluation import (COLLOCATION, METRIC_DEFINITIONS, RATE_UNITS,  # noqa: E402
                                        STATE_UNITS, T_END, dense_grid, evaluation_sets,
                                        load_forward_model, meal_jump_sizes, predict,
                                        residual_metrics, residuals, rhs_on_trajectory,
                                        solve_reference, state_metrics)
from sbinn_ultradian.model import (MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, STATE_NAMES,  # noqa: E402
                                   X0, intake)

OUT = ROOT / "results" / "validation" / "forward"
FIG = OUT / "figures"
CKPT = ROOT / "runs" / "forward_ic" / "final.pt"
REF_METHOD, REF_RTOL = "DOP853", 1e-13
CHECK_METHOD = "Radau"
RESID_MEAL_HALFWIDTH = 1.0   # min; chosen from the residual profile (see FORWARD doc)
W_ODE = (1.0, 1.0, 1e-2, 1.0, 1.0, 1.0)


def write_csv(path, header, rows):
    with open(path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in rows:
            f.write(",".join(f"{v:.6e}" if isinstance(v, float) else str(v) for v in r) + "\n")


# ------------------------------------------------------------------------------------------
# 1. Numerical reference and solver study
# ------------------------------------------------------------------------------------------
def solver_study(t):
    ref, ref_info = solve_reference(t, REF_METHOD, REF_RTOL, segmented=True)
    rows, records = [], []
    for method in ("DOP853", "Radau", "LSODA"):
        for rtol in (1e-3, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
            for seg in (True, False):
                t0 = time.perf_counter()
                x, info = solve_reference(t, method, rtol, segmented=seg)
                wall = time.perf_counter() - t0
                rel = np.abs(x - ref).max(0) / np.abs(ref).max(0)
                ic_err = np.abs(x[0] - X0).max()
                rec = dict(method=method, rtol=rtol, segmented=seg, nfev=info["nfev"],
                           nsteps=info["nsteps"], wall_s=wall, success=info["success"],
                           max_rel_err=rel.max(), ic_err=ic_err, min_state=x.min())
                records.append(rec)
                rows.append([method, f"{rtol:.0e}", seg, info["nfev"], info["nsteps"], float(wall),
                             info["success"], float(ic_err), float(x.min())]
                            + [float(v) for v in rel] + [float(rel.max())])
    header = (["method", "rtol", "segmented_at_meals", "nfev", "nsteps", "wall_s", "success",
               "ic_max_abs_err", "min_state_value"]
              + [f"max_rel_err_{s}" for s in STATE_NAMES] + ["max_rel_err_all"])
    write_csv(OUT / "solver_comparison.csv", header, rows)
    return ref, ref_info, records


def physiology(t, x):
    G_mgdl = x[:, 2] / (NOMINAL["Vg"] * 10.0)          # mg / dl  (Vg litres -> dl)
    Ip_conc = x[:, 0] / NOMINAL["Vp"]                    # mU/l = uU/ml
    Ii_conc = x[:, 1] / NOMINAL["Vi"]
    # ultradian period: spacing of glucose peaks
    pk, _ = find_peaks(x[:, 2], prominence=50.0)
    spacing = np.diff(t[pk])
    # glucose delivered by meals in [0, 1799] vs analytic sum m_j (1 - exp(-k (T - t_j)))
    k = NOMINAL["k"]
    ig = intake(t, MEAL_T_TRAIN, MEAL_Q_TRAIN, k)
    delivered_num = float(np.trapezoid(ig, t))
    delivered_ana = float(np.sum(MEAL_Q_TRAIN * (1 - np.exp(-k * (T_END - MEAL_T_TRAIN)))))
    return {
        "min_state": {s: float(x[:, i].min()) for i, s in enumerate(STATE_NAMES)},
        "h_states_nonnegative": bool((x[:, 3:] >= -1e-9).all()),
        "G_mg_per_dl_range": [float(G_mgdl.min()), float(G_mgdl.max())],
        "Ip_uU_per_ml_range": [float(Ip_conc.min()), float(Ip_conc.max())],
        "Ii_uU_per_ml_range": [float(Ii_conc.min()), float(Ii_conc.max())],
        "G_peak_times_min": [float(v) for v in t[pk]],
        "G_peak_spacing_min": [float(v) for v in spacing],
        "meal_glucose_delivered_numerical_mg": delivered_num,
        "meal_glucose_delivered_analytic_mg": delivered_ana,
        "x_at_T_end": {s: float(x[-1, i]) for i, s in enumerate(STATE_NAMES)},
    }


# ------------------------------------------------------------------------------------------
# 2. Forward SBINN metrics
# ------------------------------------------------------------------------------------------
def forward_metrics(model, sets, ref_full_t, ref_full_x, ranges):
    rows, table = [], {}
    x0_hat = predict(model, [0.0])[0]
    ic_abs = np.abs(x0_hat - X0)

    def add(name, t, x_ref, note=""):
        xh = predict(model, t)
        m = state_metrics(xh, x_ref, ranges)
        table[name] = {k: v.tolist() for k, v in m.items()} | {"n": len(t)}
        for i, s in enumerate(STATE_NAMES):
            rows.append([name, s, STATE_UNITS[i], len(t), float(m["rel_l2"][i]), float(m["rmse"][i]),
                         float(m["nrmse"][i]), float(m["mae"][i]), float(m["max_ae"][i]),
                         float(ic_abs[i]), note])

    lookup = {round(v, 6): i for i, v in enumerate(ref_full_t)}
    for name, t in sets.items():
        idx = np.array([lookup[round(v, 6)] for v in t])
        add(name, t, ref_full_x[idx], "interpolation inside training window [0,1799] min")
    # temporal extrapolation (separate): 1799 < t < 2000, forcing = the 3 training meals
    t_ex = np.round(np.arange(1799.1, 2000.0, 0.1), 6)
    x_ex, _ = solve_reference(np.r_[0.0, t_ex], REF_METHOD, REF_RTOL)
    add("temporal_extrapolation_1799_2000", t_ex, x_ex[1:],
        "extrapolation beyond training window; forcing known (3 meals; next meal at 2000 not included)")
    header = ["subset", "state", "unit", "n_points", "rel_l2", "rmse", "nrmse", "mae", "max_ae",
              "ic_abs_err", "note"]
    write_csv(OUT / "metrics.csv", header, rows)
    return table, ic_abs, x0_hat


# ------------------------------------------------------------------------------------------
# 3. Residual analysis
# ------------------------------------------------------------------------------------------
def residual_analysis(model, sets, ref_full_t, ref_full_x):
    f_true = rhs_on_trajectory(ref_full_t, ref_full_x)
    f_scale = np.sqrt(np.mean(f_true ** 2, axis=0))
    unseen = sets["unseen_interior"]
    r_unseen = residuals(model, unseen)
    dist = np.min(np.abs(unseen[:, None] - MEAL_T_TRAIN[None, :]), axis=1)
    groups = {
        "unseen_away_from_meal_jumps": (unseen[dist > RESID_MEAL_HALFWIDTH], r_unseen[dist > RESID_MEAL_HALFWIDTH]),
        "unseen_within_1min_of_meal": (unseen[dist <= RESID_MEAL_HALFWIDTH], r_unseen[dist <= RESID_MEAL_HALFWIDTH]),
        "collocation_points": (COLLOCATION, residuals(model, COLLOCATION)),
    }
    rows, table = [], {}
    for name, (t, r) in groups.items():
        m = residual_metrics(r, f_scale, W_ODE)
        table[name] = {k: v.tolist() for k, v in m.items()} | {"n": len(t)}
        for i, s in enumerate(STATE_NAMES):
            rows.append([name, s, RATE_UNITS[i], len(t), float(m["rms"][i]), float(m["mean_abs"][i]),
                         float(m["max_abs"][i]), float(m["rms_over_rms_f"][i]),
                         float(m["weighted_mse_training_units"][i])])
    header = ["subset", "equation", "unit", "n_points", "rms", "mean_abs", "max_abs",
              "rms_over_rms_of_true_rhs", "weighted_mse_training_units"]
    write_csv(OUT / "residual_metrics.csv", header, rows)
    # sensitivity of the "away from meals" residual to the exclusion half-width
    sens = []
    for w in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0):
        sel = dist > w
        for i, s in enumerate(STATE_NAMES):
            ri = r_unseen[sel, i]
            sens.append([w, s, RATE_UNITS[i], int(sel.sum()), float(np.sqrt(np.mean(ri ** 2))),
                         float(np.max(np.abs(ri)))])
    write_csv(OUT / "residual_meal_window_sensitivity.csv",
              ["excluded_halfwidth_min", "equation", "unit", "n_points", "rms", "max_abs"], sens)
    return groups, f_scale, table


def residual_error_link(model, ref_full_t, ref_full_x, groups):
    """Per 30-min bin: RMS residual (away from meal jumps) vs RMS state error; Spearman rho.
    Also cumulative integral of |r| up to the bin end vs error (errors accumulate in time)."""
    t_u, r_u = groups["unseen_away_from_meal_jumps"]
    lookup = {round(v, 6): i for i, v in enumerate(ref_full_t)}
    x_ref = ref_full_x[[lookup[round(v, 6)] for v in t_u]]
    e = predict(model, t_u) - x_ref
    edges = np.arange(0.0, 1800.0 + 1e-9, 30.0)
    b = np.clip(np.digitize(t_u, edges) - 1, 0, len(edges) - 2)
    rows, out = [], {}
    dt = np.gradient(t_u)
    for i, s in enumerate(STATE_NAMES):
        rr = np.array([np.sqrt(np.mean(r_u[b == j, i] ** 2)) for j in range(len(edges) - 1)])
        ee = np.array([np.sqrt(np.mean(e[b == j, i] ** 2)) for j in range(len(edges) - 1)])
        cum = np.cumsum([np.sum(np.abs(r_u[b == j, i]) * dt[b == j]) for j in range(len(edges) - 1)])
        rho_local = spearmanr(rr, ee).statistic
        rho_cum = spearmanr(cum, ee).statistic
        out[s] = {"bin_rms_residual": rr.tolist(), "bin_rms_error": ee.tolist(),
                  "spearman_local": float(rho_local), "spearman_cumulative": float(rho_cum)}
        rows.append([s, len(edges) - 1, float(rho_local), float(rho_cum)])
    write_csv(OUT / "residual_error_correlation.csv",
              ["state", "n_bins_30min", "spearman_rms_residual_vs_rms_error",
               "spearman_cumulative_abs_residual_vs_rms_error"], rows)
    return out, edges


def meal_kink_budget(model):
    """Error budget at each meal: e_G(t_j) - e_G(t_j - 3) vs integral of r_G over [t_j - 3, t_j].
    Since de/dt = r + [f(xhat) - f(x)], the two agree when the residual dominates."""
    rows = []
    for tj in MEAL_T_TRAIN:
        t = np.linspace(tj - 3.0, tj, 30001)
        integral = float(np.trapezoid(residuals(model, t)[:, 2], t))
        x, _ = solve_reference(np.r_[0.0, tj - 3.0, tj], REF_METHOD, REF_RTOL)
        e0 = float(predict(model, [tj - 3.0])[0, 2] - x[1, 2])
        e1 = float(predict(model, [tj])[0, 2] - x[2, 2])
        rows.append([float(tj), integral, e1 - e0, e1])
    write_csv(OUT / "meal_kink_error_budget.csv",
              ["meal_time_min", "integral_rG_mg", "error_change_G_mg", "error_G_at_meal_mg"], rows)
    return rows


# ------------------------------------------------------------------------------------------
# 4. Information audit of the forward run (static, from config + checkpoint)
# ------------------------------------------------------------------------------------------
def information_audit(state):
    cfg = json.loads((ROOT / "results" / "forward_ic" / "config.json").read_text())
    hist = json.loads((ROOT / "results" / "forward_ic" / "history.json").read_text())
    keys = list(state["model"].keys())
    return {
        "config_problem": cfg["problem"], "config_mode": cfg["mode"], "config_infer": cfg["infer"],
        "stage1_logged": any(s == 1 for s in hist["stage"]),
        "data_loss_all_nan": bool(np.all(np.isnan(np.array(hist["data"], float)))),
        "checkpoint_buffers": [k for k in keys if not k.startswith("net.")],
        "checkpoint_has_x1": "x1" in keys,
        "inferred_parameter_count": int(state["params"]["raw"].numel()),
        "x0_buffer": state["model"]["x0"].flatten().tolist(),
        "output_scale_buffer": state["model"]["scale"].flatten().tolist(),
        "iterations_logged": int(max(hist["it"])),
    }


def main():
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    sets = evaluation_sets()
    t_full = sets["full_domain"]
    ref_x, ref_info, solver_records = solver_study(t_full)
    chk_x, chk_info = solve_reference(t_full, CHECK_METHOD, REF_RTOL)
    ref_vs_check = (np.abs(ref_x - chk_x).max(0) / np.abs(ref_x).max(0)).tolist()
    ranges = ref_x.max(0) - ref_x.min(0)
    phys = physiology(t_full, ref_x)

    model, state = load_forward_model(CKPT)
    stored = np.load(ROOT / "results" / "forward_ic" / "nn_prediction.npy")
    reload_diff = float(np.abs(predict(model, COLLOCATION).astype(np.float32) - stored).max())
    metrics, ic_abs, x0_hat = forward_metrics(model, sets, t_full, ref_x, ranges)
    groups, f_scale, resid = residual_analysis(model, sets, t_full, ref_x)
    link, edges = residual_error_link(model, t_full, ref_x, groups)
    audit = information_audit(state)
    kink = meal_kink_budget(model)
    e_full = np.abs(predict(model, t_full) - ref_x)
    max_err_loc = {s: {"t_min": float(t_full[np.argmax(e_full[:, i])]), "abs_err": float(e_full[:, i].max()),
                       "distance_to_nearest_meal_min": float(np.min(np.abs(t_full[np.argmax(e_full[:, i])] - MEAL_T_TRAIN)))}
                   for i, s in enumerate(STATE_NAMES)}

    summary = {
        "reference": {"method": REF_METHOD, "rtol": REF_RTOL, "atol": "rtol * [100,100,1e4,100,100,100]",
                      "segmented_at_meals": True, "info": ref_info,
                      "cross_check_method": CHECK_METHOD, "cross_check_info": chk_info,
                      "max_rel_diff_ref_vs_check_per_state": ref_vs_check},
        "physiology": phys,
        "meal_jumps_mg_per_min": meal_jump_sizes().tolist(),
        "evaluation_sets_sizes": {k: int(len(v)) for k, v in sets.items()},
        "reference_ranges": dict(zip(STATE_NAMES, ranges.tolist())),
        "checkpoint_reload_max_abs_diff_vs_stored_prediction": reload_diff,
        "x0_hat": x0_hat.tolist(), "ic_abs_err": ic_abs.tolist(),
        "metrics": metrics, "residuals": resid, "rms_true_rhs": f_scale.tolist(),
        "residual_error_link": {s: {k: v for k, v in d.items() if k.startswith("spearman")}
                                for s, d in link.items()},
        "information_audit": audit, "max_error_location_full_domain": max_err_loc, "meal_kink_budget": kink, "metric_definitions": METRIC_DEFINITIONS,
        "residual_meal_halfwidth_min": RESID_MEAL_HALFWIDTH,
        "wall_s": time.perf_counter() - t_start,
        "versions": {"torch": torch.__version__, "numpy": np.__version__},
    }
    (OUT / "validation_summary.json").write_text(json.dumps(summary, indent=1))

    from forward_figures import make_all  # local module next to this script
    make_all(FIG, model, sets, t_full, ref_x, solver_records, groups, link, edges)
    print(json.dumps({k: summary[k] for k in ("reference", "checkpoint_reload_max_abs_diff_vs_stored_prediction",
                                               "ic_abs_err", "wall_s")}, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
