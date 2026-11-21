"""Convergence diagnostics for inverse runs (Milestone 4, docs/audit/CONVERGENCE_ANALYSIS.md).

    python scripts/convergence_diagnostics.py RUN [RUN ...] --out DIR [--tag TAG]

For each run: history-based windows (parameters, smoothed losses) and checkpoint-based
quantities (gradient norms, glucose RMSE at the observations, latent-state errors on unseen
times) for every valid checkpoint found in runs/<RUN>/checkpoints (plus --extra-ckpt-dirs).
The criterion (pre-registered, see CONVERGENCE_ANALYSIS.md §2) is evaluated on the last window.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import make_data  # noqa: E402
from sbinn_ultradian import checkpoint as ck  # noqa: E402
from sbinn_ultradian.evaluation import (T_END, evaluation_sets, predict,  # noqa: E402
                                        solve_reference, state_metrics)
from sbinn_ultradian.model import MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, STATE_NAMES, X0  # noqa: E402
from sbinn_ultradian.sbinn import SBINN, BoundedParams, ode_residual_torch, param_range  # noqa: E402

# ---- pre-registered thresholds (CONVERGENCE_ANALYSIS.md §2) ----
WINDOW = 50_000        # iterations
SMOOTH = 10            # log points (= 10,000 iterations) for median-smoothed losses
PC_MAX_REL_CHANGE = 0.01
PROGRESS_REDUCTION = 0.30   # block 2 only if the max parameter drift per 50k fell by >= 30%
PROGRESS_FEWER_PARAMS = 3   # ... or at least 3 fewer parameters exceed the 1% drift threshold
# OC / GC: no detectable log-linear trend of the (total / data) loss over the window, i.e. the
# 95% CI of the OLS slope of log(loss) vs iteration contains 0. Fixed-threshold tests on loss
# changes are impossible here: log-sd of the logged losses is about 1.1 (Adam jitter).
W_ODE = np.array([1, 1, 1e-2, 1, 1, 1])


def global_it(stage, it, s1=10_000):
    return np.where(np.asarray(stage) == 1, it, np.asarray(it) + s1)


def history_windows(h, names):
    st, it = np.array(h["stage"]), np.array(h["it"])
    sel = st == 2
    it2 = it[sel]
    P = np.array([[p[n] for n in names] for p in h["params"]])[sel]
    data = np.array(h["data"], float)[sel]
    ode = (np.array(h["ode"])[sel] * W_ODE).sum(1)
    total = 1e-2 * data + ode
    rows = []
    for end in range(WINDOW, int(it2.max()) + 1, 10_000):
        i1 = np.where(it2 == end)[0]
        i0 = np.where(it2 == end - WINDOW)[0]
        if not len(i1) or not len(i0):
            continue
        i1, i0 = i1[0], i0[0]
        rel = np.abs(P[i1] - P[i0]) / np.abs(P[i1])

        def med(x, i):
            return float(np.median(x[max(0, i - SMOOTH + 1): i + 1]))

        def trend(y):
            xs = it2[i0:i1 + 1].astype(float)
            ys = np.log(y[i0:i1 + 1])
            X = np.c_[np.ones_like(xs), xs - xs.mean()]
            beta, *_ = np.linalg.lstsq(X, ys, rcond=None)
            res = ys - X @ beta
            se = np.sqrt(res.var(ddof=2) / ((xs - xs.mean()) ** 2).sum())
            lo, hi = (beta[1] - 1.96 * se) * WINDOW, (beta[1] + 1.96 * se) * WINDOW
            return float(np.expm1(beta[1] * WINDOW)), float(np.expm1(lo)), float(np.expm1(hi))
        oc = trend(total)
        gc = trend(data)
        rows.append({"it_end": int(end), "max_rel_param_change": float(rel.max()),
                     "argmax_param": names[int(rel.argmax())],
                     "n_params_over_1pct": int((rel > PC_MAX_REL_CHANGE).sum()),
                     "total_loss_trend_50k": oc[0], "total_loss_trend_ci95": oc[1:],
                     "data_loss_trend_50k": gc[0], "data_loss_trend_ci95": gc[1:],
                     "median_total_loss": med(total, i1), "median_data_loss_mg2": med(data, i1),
                     "per_param_rel_change": dict(zip(names, map(float, rel)))})
    return rows


def checkpoint_quantities(payload, names, data, ref, sets, lookup, ranges):
    t, sim, idx, g = data
    x1 = payload["normalization"]["x1"].double().numpy().ravel()
    model = SBINN(X0, 0.0, T_END, mode="endpoints", x1=x1)
    model.load_state_dict(payload["model"])
    params = BoundedParams(names)
    params.load_state_dict(payload["params"])
    fixed = {k: v for k, v in NOMINAL.items() if k not in names}
    tc = torch.as_tensor(t.astype(np.float32).reshape(-1, 1))
    to = torch.as_tensor(t[idx].astype(np.float32).reshape(-1, 1))
    go = torch.as_tensor(g.astype(np.float32).reshape(-1, 1))
    mt = torch.as_tensor(MEAL_T_TRAIN.astype(np.float32).reshape(1, -1))
    mq = torch.as_tensor(MEAL_Q_TRAIN.astype(np.float32).reshape(1, -1))
    model.zero_grad()
    params.raw.grad = None
    data_l = torch.mean((model(to)[:, 2:3] - go) ** 2)
    x, dx = model.value_and_dt(tc)
    p = {k: (v.float() if torch.is_tensor(v) else v) for k, v in params.as_dict(fixed).items()}
    r = ode_residual_torch(tc, x, dx, p, mt, mq)
    total = 1e-2 * data_l + torch.sum(torch.as_tensor(W_ODE, dtype=torch.float32) * torch.mean(r ** 2, 0))
    total.backward()
    g_par = params.raw.grad.detach()
    g_net = torch.sqrt(sum((q.grad.detach() ** 2).sum() for q in model.parameters()))
    # gradient w.r.t. log-parameters: dL/dln(theta) = dL/draw * draw/dln(theta)
    vals = params.values().detach()
    th = torch.tanh(params.raw.detach())
    dtheta_draw = (params.hi - params.lo) * (1 - th ** 2) / 2
    g_log = g_par * vals / dtheta_draw
    with torch.no_grad():
        g_rmse = float(torch.sqrt(torch.mean((model(to)[:, 2:3] - go) ** 2)))
    xu = predict(model, sets["unseen_interior"])
    xr = ref[[lookup[round(v, 6)] for v in sets["unseen_interior"]]]
    m = state_metrics(xu, xr, ranges)
    return {"stage": payload["stage"], "it": payload["it"], "kind": payload["kind"],
            "grad_norm_raw_params": float(g_par.norm()), "grad_norm_log_params": float(g_log.norm()),
            "grad_norm_network": float(g_net), "total_loss_eval": float(total.detach()),
            "G_obs_rmse_mg": g_rmse,
            "unseen_rel_l2": dict(zip(STATE_NAMES, map(float, m["rel_l2"]))),
            "params": params.snapshot(),
            "near_bound": [n for n, v in params.snapshot().items()
                           if min(v - param_range(n)[0], param_range(n)[1] - v)
                           < 0.02 * (param_range(n)[1] - param_range(n)[0])]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra-ckpt-dirs", nargs="*", default=[])
    ap.add_argument("--history-from", default=None, help="final checkpoint to read history from")
    args = ap.parse_args()
    torch.set_num_threads(2)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    data = make_data(360, 0.0, 0)
    sets = evaluation_sets()
    ref, _ = solve_reference(sets["full_domain"], "DOP853", 1e-13)
    lookup = {round(v, 6): i for i, v in enumerate(sets["full_domain"])}
    ranges = ref.max(0) - ref.min(0)
    report = {"thresholds": {"window": WINDOW, "PC_max_rel_param_change": PC_MAX_REL_CHANGE,
                             "OC_GC": "95% CI of log-linear loss trend over the window contains 0",
                             "progress_reduction": PROGRESS_REDUCTION,
                             "progress_fewer_params": PROGRESS_FEWER_PARAMS}}
    for run in args.runs:
        dirs = [ROOT / "runs" / run / "checkpoints"] + [Path(d) for d in args.extra_ckpt_dirs]
        cks = []
        for d in dirs:
            for p in ck.candidates(d):
                try:
                    cks.append(ck.load(p))
                except ck.CheckpointError:
                    pass
        final = max(cks, key=lambda pl: (pl["stage"], pl["it"]))
        names = list(final["params"]["lo"].shape and final["initial_params"].keys())
        win = history_windows(final["history"], names)
        q = [checkpoint_quantities(pl, names, data, ref, sets, lookup, ranges)
             for pl in sorted(cks, key=lambda pl: (pl["stage"], pl["it"])) if pl["stage"] == 2
             and pl["it"] > 0]
        last = win[-1]
        crit = {"PC": last["max_rel_param_change"] <= PC_MAX_REL_CHANGE,
                "OC": last["total_loss_trend_ci95"][0] <= 0 <= last["total_loss_trend_ci95"][1],
                "GC": last["data_loss_trend_ci95"][0] <= 0 <= last["data_loss_trend_ci95"][1]}
        crit["converged"] = all(crit.values())
        report[run] = {"final_it": final["it"], "windows": win, "checkpoints": q,
                       "criterion_last_window": crit}
        with open(out / f"windows_{run}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["it_end", "max_rel_param_change", "argmax_param", "n_params_over_1pct",
                        "total_loss_trend_50k", "total_loss_trend_ci95_lo", "total_loss_trend_ci95_hi",
                        "data_loss_trend_50k", "data_loss_trend_ci95_lo", "data_loss_trend_ci95_hi",
                        "median_total_loss", "median_data_loss_mg2"] + names)
            for r in win:
                w.writerow([r[k] for k in ("it_end", "max_rel_param_change", "argmax_param",
                                           "n_params_over_1pct")]
                           + [r["total_loss_trend_50k"], *r["total_loss_trend_ci95"],
                              r["data_loss_trend_50k"], *r["data_loss_trend_ci95"],
                              r["median_total_loss"], r["median_data_loss_mg2"]]
                           + [r["per_param_rel_change"][n] for n in names])
        print(run, "last window", {k: last[k] for k in ("it_end", "max_rel_param_change",
                                                        "argmax_param", "n_params_over_1pct",
                                                        "total_loss_trend_50k", "total_loss_trend_ci95",
                                                        "data_loss_trend_50k", "data_loss_trend_ci95")}, crit)
        for c in q:
            print("  ckpt", c["it"], "|g_log|=%.3e |g_net|=%.3e Grmse=%.3f Ip=%.3e near=%s" % (
                c["grad_norm_log_params"], c["grad_norm_network"], c["G_obs_rmse_mg"],
                c["unseen_rel_l2"]["Ip"], c["near_bound"]))
    (out / "convergence_report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
