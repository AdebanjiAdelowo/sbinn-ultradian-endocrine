"""Validation utilities: high-accuracy reference solutions, evaluation grids, error metrics
and ODE residuals of a trained SBINN.

Nothing here is used during training. All definitions are stated in METRIC_DEFINITIONS so the
documents can quote them verbatim.
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.integrate import solve_ivp

from .model import MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, STATE_NAMES, X0, intake, rhs
from .sbinn import SBINN, ode_residual_torch

# Characteristic magnitudes used only to build mixed absolute tolerances (atol = rtol * scale).
STATE_SCALE = np.array([100.0, 100.0, 1.0e4, 100.0, 100.0, 100.0])
STATE_UNITS = ("mU", "mU", "mg", "mU", "mU", "mU")
RATE_UNITS = ("mU/min", "mU/min", "mg/min", "mU/min", "mU/min", "mU/min")

METRIC_DEFINITIONS = {
    "rel_l2": "||xhat - x||_2 / ||x||_2 over the N grid points of the subset",
    "rmse": "sqrt( (1/N) sum_i (xhat_i - x_i)^2 )",
    "nrmse": "RMSE / (max x - min x), with max and min of the reference over the full training "
             "domain [0, 1799] min (the same denominator for every subset)",
    "mae": "(1/N) sum_i |xhat_i - x_i|",
    "max_ae": "max_i |xhat_i - x_i|",
    "ic_abs_err": "|xhat(0) - x(0)|",
}


# ---------------------------------------------------------------------------------------------
# Numerical reference
# ---------------------------------------------------------------------------------------------
def solve_reference(t_eval, method="DOP853", rtol=1e-12, segmented=True, params=None,
                    x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN):
    """Solve Eq. (S6) and return (x at t_eval, info).

    segmented=True restarts the integrator at every meal time t_j inside the interval, so no step
    crosses the jump of IG(t) (and hence of dG/dt). segmented=False integrates straight through
    and leaves the discontinuity to step-size control.
    """
    p = dict(NOMINAL)
    if params:
        p.update(params)
    t_eval = np.asarray(t_eval, dtype=float)
    t0, t1 = float(t_eval[0]), float(t_eval[-1])
    atol = rtol * STATE_SCALE
    if segmented:
        breaks = [t0] + [float(m) for m in meal_t if t0 < m < t1] + [t1]
    else:
        breaks = [t0, t1]
    out = np.empty((len(t_eval), 6))
    y = np.asarray(x0, dtype=float)
    info = {"nfev": 0, "nsteps": 0, "success": True}
    for a, b in zip(breaks[:-1], breaks[1:]):
        last = b == t1
        mask = (t_eval >= a) & ((t_eval <= b) if last else (t_eval < b))
        sol = solve_ivp(rhs, (a, b), y, method=method, rtol=rtol, atol=atol, dense_output=True,
                        args=(p, meal_t, meal_q))
        info["nfev"] += int(sol.nfev)
        info["nsteps"] += len(sol.t) - 1
        info["success"] &= bool(sol.success)
        if mask.any():
            out[mask] = sol.sol(t_eval[mask]).T
        y = sol.sol(b)
    return out, info


# ---------------------------------------------------------------------------------------------
# Evaluation grids
# ---------------------------------------------------------------------------------------------
T_END = 1799.0           # last collocation point = end of the training window
COLLOCATION = np.arange(0.0, 1800.0, 1.0)


def dense_grid(dt=0.1, t_end=T_END):
    n = int(round(t_end / dt))
    return np.round(np.linspace(0.0, t_end, n + 1), 10)


def is_collocation(t, tol=1e-9):
    t = np.asarray(t, dtype=float)
    return (np.abs(t - np.round(t)) < tol) & (t >= 0) & (t <= T_END)


def evaluation_sets(dt=0.1, meal_window=(-30.0, 60.0), meal_t=MEAL_T_TRAIN, seed=0, n_random=2000):
    """Named time sets used for the forward evaluation (all inside [0, 1799] except 'extrap')."""
    full = dense_grid(dt)
    unseen_dense = full[~is_collocation(full)]
    rng = np.random.default_rng(seed)
    rand = np.sort(rng.uniform(0.0, T_END, n_random))
    rand = rand[~is_collocation(rand)]
    unseen = np.union1d(unseen_dense, rand)
    near = np.zeros_like(unseen, dtype=bool)
    for tj in meal_t:
        near |= (unseen >= tj + meal_window[0]) & (unseen <= tj + meal_window[1])
    return {
        "collocation": COLLOCATION.copy(),
        "unseen_interior": unseen,
        "unseen_near_meals": unseen[near],
        "unseen_away_from_meals": unseen[~near],
        "full_domain": np.union1d(full, rand),
    }


# ---------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------
def state_metrics(xhat, x, ranges):
    """Per-state metrics; xhat, x: (N, 6); ranges: (6,) max - min of the reference."""
    e = xhat - x
    rmse = np.sqrt(np.mean(e ** 2, axis=0))
    return {
        "rel_l2": np.linalg.norm(e, axis=0) / np.linalg.norm(x, axis=0),
        "rmse": rmse,
        "nrmse": rmse / ranges,
        "mae": np.mean(np.abs(e), axis=0),
        "max_ae": np.max(np.abs(e), axis=0),
    }


# ---------------------------------------------------------------------------------------------
# Trained forward SBINN
# ---------------------------------------------------------------------------------------------
def load_forward_model(ckpt_path):
    """Rebuild the forward SBINN exactly as scripts/run_experiment.py built it (mode 'ic')."""
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = SBINN(X0, 0.0, T_END, mode="ic")
    model.load_state_dict(state["model"], strict=True)
    model.eval()
    return model, state


@torch.no_grad()
def predict(model, t):
    tt = torch.as_tensor(np.asarray(t, dtype=np.float32).reshape(-1, 1))
    return model(tt).double().numpy()


def residuals(model, t, params=None, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN):
    """Physical-unit ODE residual r = dxhat/dt - f(xhat, t; p) at times t, shape (N, 6).

    Computed in float32 (the training precision) with forward-mode AD for dxhat/dt.
    """
    p = dict(NOMINAL)
    if params:
        p.update(params)
    tt = torch.as_tensor(np.asarray(t, dtype=np.float32).reshape(-1, 1))
    x, dxdt = model.value_and_dt(tt)
    mt = torch.as_tensor(np.asarray(meal_t, dtype=np.float32).reshape(1, -1))
    mq = torch.as_tensor(np.asarray(meal_q, dtype=np.float32).reshape(1, -1))
    with torch.no_grad():
        r = ode_residual_torch(tt, x.detach(), dxdt.detach(), p, mt, mq)
    return r.double().numpy()


def rhs_on_trajectory(t, x, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN):
    return np.stack([rhs(ti, xi, NOMINAL, meal_t, meal_q) for ti, xi in zip(t, x)])


def residual_metrics(r, f_scale, w_ode):
    """r: (N, 6) physical residuals. f_scale: (6,) RMS of the true right-hand side f(x(t)) over
    the training domain. w_ode: training weights (the loss uses w_s * mean r_s^2)."""
    rms = np.sqrt(np.mean(r ** 2, axis=0))
    return {
        "rms": rms,
        "mean_abs": np.mean(np.abs(r), axis=0),
        "max_abs": np.max(np.abs(r), axis=0),
        "rms_over_rms_f": rms / f_scale,
        "weighted_mse_training_units": np.asarray(w_ode) * np.mean(r ** 2, axis=0),
    }


def meal_jump_sizes(meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN, k=NOMINAL["k"]):
    """Jump of IG (and of dG/dt) at each meal time, mg/min: IG(t_j+) - IG(t_j-) = m_j k."""
    eps = 1e-9
    return np.array([intake(tj + eps, meal_t, meal_q, k) - intake(tj - eps, meal_t, meal_q, k)
                     for tj in meal_t])


__all__ = [n for n in dir() if not n.startswith("_")] + ["STATE_NAMES"]
