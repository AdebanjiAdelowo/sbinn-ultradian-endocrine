import numpy as np
import torch

from sbinn_ultradian.model import (MEAL_Q_ALL, MEAL_Q_TRAIN, MEAL_T_ALL, MEAL_T_TRAIN, NOMINAL,
                                   X0, intake, rhs, simulate)
from sbinn_ultradian.sbinn import (SBINN, TEST1_PARAMS, TEST2_PARAMS, BoundedParams,
                                   TrainConfig, ode_residual_torch, param_range, train)


def test_initial_state_units():
    # 12 uU/ml * 3 l = 36 mU, 4 uU/ml * 11 l = 44 mU, 110 mg/dl * 100 dl = 11000 mg
    assert np.allclose(X0, [36, 44, 11000, 0, 0, 0])


def test_intake_matches_definition():
    k = NOMINAL["k"]
    assert intake(299.0, MEAL_T_TRAIN, MEAL_Q_TRAIN, k) == 0.0
    assert np.isclose(intake(300.0, MEAL_T_TRAIN, MEAL_Q_TRAIN, k), 0.5 * 60e3 * k)  # H(0)=1/2
    expected = 60e3 * k * np.exp(-k * 400) + 40e3 * k * np.exp(-k * 50)
    assert np.isclose(intake(700.0, MEAL_T_TRAIN, MEAL_Q_TRAIN, k), expected)
    # each meal delivers its full carbohydrate content: integral of m k exp(-k t) = m
    t = np.linspace(0, 40000, 400001)
    total = np.trapezoid(intake(t, [0.0], [1.0], k), t)
    assert abs(total - 1.0) < 1e-3


def test_simulation_is_deterministic_and_positive():
    t = np.arange(0, 1800, 1.0)
    a, b = simulate(t), simulate(t)
    assert np.array_equal(a.x, b.x)
    assert a.x.shape == (1800, 6)
    assert np.all(a.x[:, :3] > 0)
    assert np.allclose(a.x[0], X0)


def test_torch_residual_matches_numpy_rhs():
    rng = np.random.default_rng(0)
    t = rng.uniform(0, 3000, size=50)
    x = np.column_stack([rng.uniform(20, 600, 50), rng.uniform(20, 700, 50),
                         rng.uniform(8000, 22000, 50), rng.uniform(0, 400, 50),
                         rng.uniform(0, 400, 50), rng.uniform(0, 400, 50)])
    f_np = np.stack([rhs(ti, xi, NOMINAL, MEAL_T_ALL, MEAL_Q_ALL) for ti, xi in zip(t, x)])
    td = torch.tensor(t[:, None], dtype=torch.float64)
    xd = torch.tensor(x, dtype=torch.float64)
    r = ode_residual_torch(td, xd, torch.zeros_like(xd), dict(NOMINAL),
                           torch.tensor(MEAL_T_ALL[None]), torch.tensor(MEAL_Q_ALL[None]))
    assert np.allclose(-r.numpy(), f_np, rtol=1e-9, atol=1e-9)


def test_forward_mode_derivative_matches_autograd():
    torch.manual_seed(0)
    x1 = simulate(np.array([0.0, 1799.0])).x[-1]
    m = SBINN(X0, 0.0, 1799.0, mode="endpoints", x1=x1)
    t = torch.linspace(0, 1799, 37).reshape(-1, 1)
    _, d_fwd = m.value_and_dt(t)
    t2 = t.clone().requires_grad_(True)
    y = m(t2)
    d_rev = torch.cat([torch.autograd.grad(y[:, i].sum(), t2, retain_graph=True)[0]
                       for i in range(6)], dim=1)
    assert torch.allclose(d_fwd, d_rev, rtol=1e-4, atol=1e-5)


def test_hard_constraints_hold():
    x1 = simulate(np.array([0.0, 1799.0])).x[-1]
    m = SBINN(X0, 0.0, 1799.0, mode="endpoints", x1=x1)
    y = m(torch.tensor([[0.0], [1799.0]])).detach().numpy()
    assert np.allclose(y[0], X0, rtol=1e-6) and np.allclose(y[1], x1, rtol=1e-6)
    m2 = SBINN(X0, 0.0, 1799.0, mode="ic")
    assert np.allclose(m2(torch.zeros(1, 1)).detach().numpy()[0], X0)


def test_bounded_params_stay_in_range_and_invert_init():
    for names in (TEST1_PARAMS, TEST2_PARAMS):
        bp = BoundedParams(names)
        with torch.no_grad():
            bp.raw.uniform_(-50, 50)
        v = bp.values().detach().numpy()
        lo, hi = np.array([param_range(n) for n in names]).T
        assert np.all(v >= lo) and np.all(v <= hi)
    guess = {n: NOMINAL[n] * 1.1 if n not in ("ti",) else 120.0 for n in TEST1_PARAMS}
    snap = BoundedParams(TEST1_PARAMS, init=guess).snapshot()
    assert all(np.isclose(snap[n], guess[n], rtol=1e-9) for n in TEST1_PARAMS)


def test_training_smoke_is_deterministic():
    t = np.arange(0, 1800, 1.0)
    sim = simulate(t)
    idx = np.r_[0, np.arange(5, 1795, 50), 1799]
    cfg = TrainConfig(stage1_iters=5, stage2_iters=5, log_every=5, threads=1, init="random")
    kw = dict(t_col=t[::30], x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN,
              t_obs=t[idx], g_obs=sim.x[idx, 2], x1=sim.x[-1])
    _, p1, h1 = train(cfg, **kw)
    _, p2, h2 = train(cfg, **kw)
    assert h1["total"] == h2["total"]
    assert p1.snapshot() == p2.snapshot()
    assert np.isfinite(h1["total"]).all()
