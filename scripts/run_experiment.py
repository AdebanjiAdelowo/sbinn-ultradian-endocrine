"""Run one SBINN experiment (forward or inverse) and write results/<name>/.

Examples
--------
Forward problem (all parameters known, no glucose data, only x(0) imposed):
    uv run python scripts/run_experiment.py --name forward --problem forward --iters 100000

Inverse Test 1 as in the reference code (17 parameters, glucose only):
    uv run python scripts/run_experiment.py --name inv_t1_center --problem inverse --params test1 \
        --init center --iters 600000
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sbinn_ultradian.model import (MEAL_Q_ALL, MEAL_Q_TRAIN, MEAL_T_ALL,  # noqa: E402
                                   MEAL_T_TRAIN, NOMINAL, STATE_NAMES, X0, simulate)
from sbinn_ultradian.sbinn import TEST1_PARAMS, TEST2_PARAMS, TrainConfig, train  # noqa: E402


def make_data(n_obs: int, noise: float, data_seed: int):
    """Reference solution on t = 0, 1, ..., 1799 min and G observations sampled from it.

    Follows the reference code: n_obs random interior indices plus both end points.
    Noise is zero-mean Gaussian with std = noise * std(G) over the training window.
    """
    t = np.arange(0, 1800, 1.0)
    sim = simulate(t)
    rng = np.random.default_rng(data_seed)
    idx = np.r_[0, np.sort(rng.choice(np.arange(1, 1799), size=n_obs, replace=False)), 1799]
    g = sim.x[idx, 2].copy()
    if noise > 0:
        g = g + rng.normal(0.0, noise * sim.x[:, 2].std(), size=g.shape)
    return t, sim, idx, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--problem", choices=["forward", "inverse"], required=True)
    ap.add_argument("--params", choices=["test1", "test2"], default="test1")
    ap.add_argument("--init", choices=["center", "random", "nominal"], default="center")
    ap.add_argument("--mode", choices=["endpoints", "ic"], default=None)
    ap.add_argument("--iters", type=int, default=600_000)
    ap.add_argument("--stage1", type=int, default=10_000)
    ap.add_argument("--n-obs", type=int, default=360)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-decay-every", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--log-every", type=int, default=1000)
    ap.add_argument("--ckpt-every-iters", type=int, default=5000)
    ap.add_argument("--ckpt-every-seconds", type=float, default=300.0)
    ap.add_argument("--no-checkpoint", action="store_true", help="disable checkpoints and resume")
    ap.add_argument("--extend-from", default=None,
                    help="final checkpoint of a finished run to continue (same settings, larger --iters)")
    args = ap.parse_args()

    out = ROOT / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)
    t, sim, idx, g_obs = make_data(args.n_obs, args.noise, args.data_seed)

    if args.problem == "forward":
        mode = args.mode or "ic"
        cfg = TrainConfig(mode=mode, infer=(), stage1_iters=0, stage2_iters=args.iters,
                          lr=args.lr, lr_decay_every=args.lr_decay_every, seed=args.seed,
                          threads=args.threads, log_every=args.log_every)
        data_kw = {}
    else:
        mode = args.mode or "endpoints"
        names = TEST1_PARAMS if args.params == "test1" else TEST2_PARAMS
        cfg = TrainConfig(mode=mode, infer=names, init=args.init, stage1_iters=args.stage1,
                          stage2_iters=args.iters, lr=args.lr,
                          lr_decay_every=args.lr_decay_every, seed=args.seed,
                          threads=args.threads, log_every=args.log_every)
        data_kw = dict(t_obs=t[idx], g_obs=g_obs)

    ckpt_dir = ROOT / "runs" / args.name / "checkpoints"
    if not args.no_checkpoint:
        cfg.ckpt_dir = str(ckpt_dir)
        cfg.ckpt_every_iters = args.ckpt_every_iters
        cfg.ckpt_every_seconds = args.ckpt_every_seconds
    if args.extend_from:
        if args.no_checkpoint:
            sys.exit("--extend-from needs checkpointing")
        cfg.extend_from = str(Path(args.extend_from).resolve())

    config = {**vars(args), "mode": mode, "infer": list(cfg.infer),
              "w_ode": cfg.w_ode, "w_data": cfg.w_data}
    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text())
        if old != json.loads(json.dumps(config)):
            sys.exit(f"{cfg_path} exists with a different configuration; use a new --name")
    else:
        cfg_path.write_text(json.dumps(config, indent=2))
    obs_path = out / "glucose_observations.csv"
    if not obs_path.exists():
        np.savetxt(obs_path, np.c_[t[idx], g_obs], delimiter=",", header="t_min,G_mg", comments="")

    t_start = time.time()
    log = open(out / "train.log", "a")
    print(f"=== session start {time.strftime('%Y-%m-%d %H:%M:%S')} pid {os.getpid()} ===",
          file=log, flush=True)

    def log_msg(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", file=log, flush=True)

    def cb(stage, it, hist):
        if it % (10 * args.log_every) == 0:
            ode = hist["ode"][-1]
            msg = (f"[{time.time() - t_start:7.0f}s] stage {stage} it {it:7d} "
                   f"data {hist['data'][-1]:.3e} ode {' '.join(f'{v:.1e}' for v in ode)}")
            if cfg.infer:
                p = hist["params"][-1]
                msg += " | " + " ".join(f"{k}={p[k]:.4g}" for k in p)
            print(msg, file=log, flush=True)

    x1 = sim.x[-1] if mode == "endpoints" else None
    model, params, hist = train(cfg, t_col=t, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN,
                                x1=x1, callback=cb, log=log_msg, **data_kw)
    wall = time.time() - t_start
    runtime = None
    if cfg.ckpt_dir:
        from sbinn_ultradian import checkpoint as ck
        runtime = ck.load(ckpt_dir / ck.FINAL)["runtime"]
        log_msg(f"final checkpoint: training time {runtime['elapsed_s']:.0f} s over "
                f"{len(runtime['sessions'])} session(s), steps {runtime['steps_executed']}")
    log.close()

    # network prediction on the training window
    with torch.no_grad():
        x_nn = model(torch.as_tensor(t, dtype=torch.float32).reshape(-1, 1)).numpy()
    rel_l2 = {s: float(np.linalg.norm(x_nn[:, i] - sim.x[:, i]) / np.linalg.norm(sim.x[:, i]))
              for i, s in enumerate(STATE_NAMES)}

    inferred = params.snapshot()
    summary = {"name": args.name, "wall_s": wall,
               "training_time_s": runtime["elapsed_s"] if runtime else wall,
               "sessions": len(runtime["sessions"]) if runtime else 1,
               "optimizer_steps": runtime["steps_executed"] if runtime else None, "rel_l2_nn_vs_truth": rel_l2,
               "final_loss": {"data": hist["data"][-1], "ode": hist["ode"][-1],
                              "total": hist["total"][-1]}}

    t_long = np.arange(0, 3000, 1.0)
    truth_long = simulate(t_long, meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL)
    if cfg.infer:
        summary["params"] = {n: {"nominal": NOMINAL[n], "inferred": inferred[n],
                                 "rel_err": abs(inferred[n] - NOMINAL[n]) / abs(NOMINAL[n])}
                             for n in cfg.infer}
        # Re-solve the ODE with inferred parameters, including the unseen 2000-min meal.
        fc = simulate(t_long, params=inferred, meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL)
        win = (t_long >= 1800)
        summary["ode_with_inferred"] = {
            "rel_l2_train_window": {s: float(np.linalg.norm(fc.x[~win, i] - truth_long.x[~win, i])
                                             / np.linalg.norm(truth_long.x[~win, i]))
                                    for i, s in enumerate(STATE_NAMES)},
            "rel_l2_forecast_1800_3000": {s: float(np.linalg.norm(fc.x[win, i] - truth_long.x[win, i])
                                                   / np.linalg.norm(truth_long.x[win, i]))
                                          for i, s in enumerate(STATE_NAMES)},
        }
        np.save(out / "forecast_inferred.npy", fc.x.astype(np.float32))

    np.save(out / "nn_prediction.npy", x_nn.astype(np.float32))
    (out / "history.json").write_text(json.dumps(hist))
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    run_dir = ROOT / "runs" / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "params": params.state_dict()}, run_dir / "final.pt")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
