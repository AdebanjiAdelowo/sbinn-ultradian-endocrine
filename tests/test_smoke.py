"""Fast smoke tests of the forward and inverse problems (CPU, 1 thread, fixed seeds).

These runs are orders of magnitude shorter than the reported experiments (1,000 to 1,500
iterations instead of 200k to 800k). They check that the pipeline behaves sensibly, with loose
tolerances, and do not reproduce any reported number.
"""

import numpy as np
import torch

from sbinn_ultradian.model import (MEAL_Q_ALL, MEAL_Q_TRAIN, MEAL_T_ALL, MEAL_T_TRAIN, NOMINAL,
                                   X0, simulate)
from sbinn_ultradian.sbinn import TEST1_PARAMS, TrainConfig, ode_residual_torch, param_range, train

T = np.arange(0.0, 1800.0, 1.0)
SIM = simulate(T)


def test_training_residual_vanishes_on_reference_solution():
    """The torch ODE residual used in training is ~0 on the exact (DOP853) solution."""
    h = 1e-3
    t = np.arange(20.0, 1780.0, 7.0)
    t = t[np.min(np.abs(t[:, None] - MEAL_T_ALL[None]), axis=1) > 1.0]   # away from meal jumps
    # one solve on a grid starting at t = 0 (simulate imposes x0 at the first requested time)
    xs = simulate(np.r_[0.0, np.column_stack([t - h, t, t + h]).ravel()]).x[1:].reshape(-1, 3, 6)
    x, dxdt = xs[:, 1], (xs[:, 2] - xs[:, 0]) / (2 * h)
    scale = np.sqrt(np.mean(dxdt ** 2, axis=0))

    def rel_rms(p):
        r = ode_residual_torch(torch.tensor(t[:, None]), torch.tensor(x), torch.tensor(dxdt), p,
                               torch.tensor(MEAL_T_ALL[None]), torch.tensor(MEAL_Q_ALL[None]))
        return np.sqrt(np.mean(r.numpy() ** 2, axis=0)) / scale

    assert np.all(rel_rms(dict(NOMINAL)) < 1e-6)           # about 1e-9 on the reference machine
    wrong = dict(NOMINAL, tp=1.1 * NOMINAL["tp"])           # negative control
    assert rel_rms(wrong)[0] > 1e-2


def test_forward_problem_short_run_reduces_residual():
    """Forward problem: all parameters known, no data, only x(0) imposed."""
    cfg = TrainConfig(mode="ic", infer=(), stage1_iters=0, stage2_iters=1000, log_every=100,
                      threads=1, seed=0)
    model, _, hist = train(cfg, t_col=T[::10], x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN)
    total = np.asarray(hist["total"])
    assert np.isfinite(total).all()
    assert np.all(np.isnan(hist["data"]))                 # no observations are used
    assert total[-1] < total[0] / 50                       # about 320x on the reference machine
    with torch.no_grad():
        assert np.allclose(model(torch.zeros(1, 1)).numpy()[0], X0)


def test_inverse_problem_short_run_seed0():
    """Inverse problem, Test 1, random start (seed 0): fit improves and parameter error falls."""
    idx = np.r_[0, np.sort(np.random.default_rng(0).choice(np.arange(1, 1799), 60, replace=False)),
                1799]
    cfg = TrainConfig(stage1_iters=500, stage2_iters=1000, log_every=100, threads=1,
                      init="random", seed=0)
    _, params, hist = train(cfg, t_col=T[::10], x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN,
                            t_obs=T[idx], g_obs=SIM.x[idx, 2], x1=SIM.x[-1])

    def rel_err(snap):
        return np.array([abs(snap[n] - NOMINAL[n]) / NOMINAL[n] for n in TEST1_PARAMS])

    final = params.snapshot()
    e0, e1 = rel_err(hist["params"][0]), rel_err(final)
    data = np.asarray(hist["data"])
    ode = np.asarray(hist["ode"]).sum(axis=1)
    stage2 = np.asarray(hist["stage"]) == 2

    assert np.isfinite(hist["total"]).all()
    assert all(param_range(n)[0] <= final[n] <= param_range(n)[1] for n in TEST1_PARAMS)
    assert np.sqrt(data[-1]) < np.sqrt(data[0]) / 20       # glucose RMSE, about 65x reference
    assert ode[stage2][-1] < ode[stage2][0] / 5            # about 14x on the reference machine
    # loose: about 40% -> 17% median error on the reference machine
    assert np.median(e1) < 0.75 * np.median(e0)
