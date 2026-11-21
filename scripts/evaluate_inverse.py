"""Evaluate finished inverse runs (protocol: docs/audit/INVERSE_EXPERIMENT_PROTOCOL.md §3).

    PYTHONPATH=src .venv/bin/python scripts/evaluate_inverse.py            # final checkpoints only
    PYTHONPATH=src .venv/bin/python scripts/evaluate_inverse.py --provisional  # latest valid
                                                                             # checkpoint (testing)
Writes results/validation/inverse/{parameter_comparison,state_metrics,forecast_metrics,
residual_metrics,run_summary}.csv, inverse_summary.json and figures/ (PNG + PDF).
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
sys.path.insert(0, str(ROOT / "src"))

from sbinn_ultradian import checkpoint as ck  # noqa: E402
from sbinn_ultradian.evaluation import (COLLOCATION, RATE_UNITS, STATE_UNITS, T_END,  # noqa: E402
                                        evaluation_sets, predict, residual_metrics, residuals,
                                        rhs_on_trajectory, solve_reference, state_metrics)
from sbinn_ultradian.model import (MEAL_Q_ALL, MEAL_Q_TRAIN, MEAL_T_ALL, MEAL_T_TRAIN,  # noqa: E402
                                   NOMINAL, STATE_NAMES, X0)
from sbinn_ultradian.sbinn import SBINN, BoundedParams, param_range  # noqa: E402

RUNS = {"A": "m3A_t1_center", "B": "m3B_t1_random_s0", "C": "m3C_t1_random_s1",
        "D": "m3D_t2_random_s0"}
OUT = ROOT / "results" / "validation" / "inverse"
REF = ("DOP853", 1e-13)
NEAR_BOUND = 0.02
# Table 5 of the paper (U0/C3, Um/C3 converted with C3 = 100)
PAPER = {"test1": {"E": 0.209, "tp": 6.58, "ti": 96.6, "td": 11.8, "k": 0.00837, "Rm": 232,
                   "a1": 6.56, "C1": 321, "C2": 52.6, "C4": 67.1, "C5": 25.2, "Ub": 68.3,
                   "U0": 4.64, "Um": 79.0, "Rg": 182, "alpha": 7.89, "beta": 1.91},
         "test2": {"Vp": 2.97, "Vi": 9.25, "Vg": 11.3, "E": 0.216, "tp": 6.30, "ti": 136,
                   "td": 11.6, "k": 0.00833, "Rm": 198, "a1": 6.48, "C1": 277, "C2": 44.9,
                   "C4": 73.9, "C5": 25.6, "Ub": 73.6, "U0": 4.63, "Um": 97.5, "Rg": 182,
                   "alpha": 7.94, "beta": 1.85}}


def write(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.6e}" if isinstance(v, float) else v for v in r])


def load_run(name, provisional):
    d = ROOT / "runs" / name / "checkpoints"
    if provisional:
        payload, path = None, None
        for p in ck.candidates(d):
            try:
                payload, path = ck.load(p), p
                break
            except ck.CheckpointError:
                continue
    else:
        path = d / ck.FINAL
        payload = ck.load(path)
    cfg = json.loads((ROOT / "results" / name / "config.json").read_text())
    obs = np.loadtxt(ROOT / "results" / name / "glucose_observations.csv", delimiter=",", skiprows=1)
    names = tuple(cfg["infer"])
    x1 = payload["normalization"]["x1"].double().numpy().ravel()
    model = SBINN(X0, 0.0, T_END, mode="endpoints", x1=x1)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    params = BoundedParams(names)
    params.load_state_dict(payload["params"], strict=True)
    return {"name": name, "cfg": cfg, "payload": payload, "path": path, "model": model,
            "params": params, "obs": obs, "names": names, "x1": x1}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provisional", action="store_true")
    ap.add_argument("--runs", nargs="*", default=None, help="KEY=run_name pairs (default: A-D)")
    ap.add_argument("--out", default=None, help="output directory (default: results/validation/inverse)")
    args = ap.parse_args()
    global OUT, RUNS
    if args.runs:
        RUNS = dict(kv.split("=", 1) for kv in args.runs)
    if args.out:
        OUT = Path(args.out).resolve()
    if args.provisional:   # never mix provisional numbers into the deliverable folder
        OUT = ROOT / "runs" / "_provisional_inverse_eval"
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)

    sets = evaluation_sets()
    t_full = sets["full_domain"]
    ref_x, _ = solve_reference(t_full, *REF)
    lookup = {round(v, 6): i for i, v in enumerate(t_full)}
    ranges = ref_x.max(0) - ref_x.min(0)
    f_scale = np.sqrt(np.mean(rhs_on_trajectory(t_full, ref_x) ** 2, axis=0))
    x1799_true = ref_x[lookup[round(T_END, 6)]]
    t_fc = np.round(np.arange(T_END, 3000.0 + 1e-9, 0.1), 6)
    truth_fc, _ = solve_reference(t_fc, *REF, x0=x1799_true, meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL)
    t_long = np.round(np.arange(0.0, 3000.0 + 1e-9, 0.1), 6)
    truth_long, _ = solve_reference(t_long, *REF, meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL)

    P, S, F, Rr, RS, store = [], [], [], [], [], {}
    for key, name in RUNS.items():
        run_ck = ROOT / "runs" / name / "checkpoints"
        if not run_ck.exists() or (not args.provisional and not (run_ck / ck.FINAL).exists()):
            print(f"{key} {name}: no final checkpoint, skipped")
            continue
        r = load_run(name, args.provisional)
        pl, model, cfg = r["payload"], r["model"], r["cfg"]
        test = cfg["params"]
        inferred = r["params"].snapshot()
        init = pl["initial_params"]

        # ---- parameters
        rel_f, rel_i, near = [], [], []
        for n in r["names"]:
            lo, hi = param_range(n)
            tv, iv, fv = NOMINAL[n], init[n], inferred[n]
            nb = ("lower" if fv - lo < NEAR_BOUND * (hi - lo) else
                  "upper" if hi - fv < NEAR_BOUND * (hi - lo) else "")
            rel_f.append(abs(fv - tv) / tv)
            rel_i.append(abs(iv - tv) / tv)
            if nb:
                near.append(f"{n}:{nb}")
            P.append([key, name, test, cfg["init"], cfg["seed"], n, tv, lo, hi, iv, fv, fv - tv,
                      abs(fv - tv) / tv, abs(iv - tv) / tv, nb, PAPER[test].get(n, ""),
                      abs(PAPER[test][n] - tv) / tv if n in PAPER[test] else ""])

        # ---- states
        for sname, tt in sets.items():
            xs = predict(model, tt)
            xr = ref_x[[lookup[round(v, 6)] for v in tt]]
            m = state_metrics(xs, xr, ranges)
            for i, s in enumerate(STATE_NAMES):
                S.append([key, name, sname, s, "observed (G samples)" if s == "G" else "latent",
                          len(tt), m["rel_l2"][i], m["rmse"][i], m["nrmse"][i], m["mae"][i],
                          m["max_ae"][i]])
        xu = predict(model, sets["unseen_interior"])
        xr_u = ref_x[[lookup[round(v, 6)] for v in sets["unseen_interior"]]]
        mu = state_metrics(xu, xr_u, ranges)

        # ---- glucose fit and hard constraints
        g_hat = predict(model, r["obs"][:, 0])[:, 2]
        g_rmse = float(np.sqrt(np.mean((g_hat - r["obs"][:, 1]) ** 2)))
        c0 = np.abs(predict(model, [0.0])[0] - X0)
        c1 = np.abs(predict(model, [T_END])[0] - x1799_true)

        # ---- residuals with inferred parameters
        u = sets["unseen_interior"]
        res = residuals(model, u, params=inferred)
        dist = np.min(np.abs(u[:, None] - MEAL_T_TRAIN[None]), axis=1)
        for grp, sel in (("unseen_away_from_meal_jumps", dist > 1.0),
                         ("unseen_within_1min_of_meal", dist <= 1.0)):
            rm = residual_metrics(res[sel], f_scale, (1, 1, 1e-2, 1, 1, 1))
            for i, s in enumerate(STATE_NAMES):
                Rr.append([key, name, grp, s, RATE_UNITS[i], int(sel.sum()), rm["rms"][i],
                           rm["mean_abs"][i], rm["max_abs"][i], rm["rms_over_rms_f"][i]])
        rm_away = residual_metrics(res[dist > 1.0], f_scale, (1, 1, 1e-2, 1, 1, 1))

        # ---- forecasts (physics-based, inferred parameters)
        fc, _ = solve_reference(t_fc, *REF, params=inferred, x0=x1799_true, meal_t=MEAL_T_ALL,
                                meal_q=MEAL_Q_ALL)
        rs, _ = solve_reference(t_long, *REF, params=inferred, meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL)
        fcr = {}
        windows = {"forecast_from_x1799": [("1799<t<2000", (t_fc > T_END) & (t_fc < 2000)),
                                           ("2000<=t<=3000", t_fc >= 2000)],
                   "resimulation_from_x0": [("0<=t<=1799", t_long <= T_END),
                                            ("1799<t<2000", (t_long > T_END) & (t_long < 2000)),
                                            ("2000<=t<=3000", t_long >= 2000)]}
        for kind, wins in windows.items():
            xp, xt = (fc, truth_fc) if kind.startswith("forecast") else (rs, truth_long)
            for wname, sel in wins:
                m = state_metrics(xp[sel], xt[sel], ranges)
                fcr[(kind, wname)] = m
                for i, s in enumerate(STATE_NAMES):
                    F.append([key, name, kind, wname, s, int(sel.sum()), m["rel_l2"][i],
                              m["rmse"][i], m["nrmse"][i], m["max_ae"][i]])

        rt = pl["runtime"]
        hist = pl["history"]
        RS.append([key, name, test, cfg["init"], cfg["seed"], len(r["names"]), pl["kind"],
                   rt["elapsed_s"], len(rt["sessions"]), rt["steps_executed"],
                   float(np.median(rel_i)), float(np.median(rel_f)), float(np.max(rel_f)),
                   sum(v < 0.10 for v in rel_f), ";".join(near), g_rmse, hist["data"][-1],
                   float(c0.max()), float(c1.max()),
                   float(np.max(mu["rel_l2"][[0, 1, 3, 4, 5]])), float(mu["rel_l2"][2]),
                   float(np.max(rm_away["rms_over_rms_f"])),
                   float(fcr[("forecast_from_x1799", "2000<=t<=3000")]["rel_l2"][2]),
                   float(np.max(fcr[("forecast_from_x1799", "2000<=t<=3000")]["rel_l2"])),
                   float(fcr[("resimulation_from_x0", "0<=t<=1799")]["rel_l2"][2])])
        store[key] = {"name": name, "test": test, "init_kind": cfg["init"], "seed": cfg["seed"],
                      "inferred": inferred, "initial": init, "hist": hist,
                      "nn_full": predict(model, t_full), "obs": r["obs"], "fc": fc, "rs": rs,
                      "checkpoint": str(r["path"].relative_to(ROOT)), "kind": pl["kind"]}

    write(OUT / "parameter_comparison.csv",
          ["exp", "run", "test", "init", "seed", "parameter", "truth", "lower_bound", "upper_bound",
           "initial", "inferred", "signed_error", "rel_error", "initial_rel_error", "near_bound",
           "paper_table5", "paper_rel_error"], P)
    write(OUT / "state_metrics.csv",
          ["exp", "run", "subset", "state", "role", "n_points", "rel_l2", "rmse", "nrmse", "mae",
           "max_ae"], S)
    write(OUT / "forecast_metrics.csv",
          ["exp", "run", "kind", "window", "state", "n_points", "rel_l2", "rmse", "nrmse", "max_ae"], F)
    write(OUT / "residual_metrics.csv",
          ["exp", "run", "subset", "equation", "unit", "n_points", "rms", "mean_abs", "max_abs",
           "rms_over_rms_of_true_rhs"], Rr)
    write(OUT / "run_summary.csv",
          ["exp", "run", "test", "init", "seed", "n_inferred", "checkpoint_kind", "training_time_s",
           "sessions", "optimizer_steps", "median_initial_rel_err", "median_final_rel_err",
           "max_final_rel_err", "n_params_within_10pct", "near_bound", "G_obs_rmse_mg",
           "final_data_loss_mse", "ic_constraint_max_abs_err", "terminal_constraint_max_abs_err",
           "latent_unseen_rel_l2_max", "G_unseen_rel_l2", "residual_away_max_rms_over_rms_f",
           "forecast_G_rel_l2_after_meal", "forecast_max_state_rel_l2_after_meal",
           "resim_G_rel_l2_train_window"], RS)
    meta = {"provisional": args.provisional,
            "runs": {k: {kk: v[kk] for kk in ("name", "checkpoint", "kind")} for k, v in store.items()}}
    (OUT / "inverse_summary.json").write_text(json.dumps(meta, indent=1))

    from inverse_figures import make_all
    make_all(OUT / "figures", store, t_full, ref_x, t_fc, truth_fc, t_long, truth_long, PAPER)
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    main()
