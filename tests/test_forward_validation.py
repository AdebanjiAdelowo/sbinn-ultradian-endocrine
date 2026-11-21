"""Milestone 2 tests: numerical reference, state ordering, transforms, meal input, residuals,
evaluation grids, metric definitions and absence of forward supervision. CPU only, deterministic,
no network access."""

import numpy as np
import pytest
import torch

from sbinn_ultradian.evaluation import (COLLOCATION, T_END, dense_grid, evaluation_sets,
                                        is_collocation, meal_jump_sizes, residual_metrics,
                                        rhs_on_trajectory, solve_reference, state_metrics)
from sbinn_ultradian.model import (MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, STATE_NAMES, X0, intake,
                                   rhs, simulate)
from sbinn_ultradian.sbinn import SBINN, TrainConfig, ode_residual_torch, train

T_SHORT = np.linspace(0.0, 700.0, 7001)  # covers two meals, keeps tests fast


# -- numerical reference ---------------------------------------------------------------------
def test_reference_methods_agree():
    a, ia = solve_reference(T_SHORT, "DOP853", 1e-11)
    b, ib = solve_reference(T_SHORT, "Radau", 1e-11)
    c = simulate(T_SHORT).x
    assert ia["success"] and ib["success"]
    scale = np.abs(a).max(0)
    assert np.all(np.abs(a - b).max(0) / scale < 1e-8)
    assert np.all(np.abs(a - c).max(0) / scale < 1e-8)


def test_reference_converges_under_tolerance_refinement():
    ref, _ = solve_reference(T_SHORT, "DOP853", 1e-12)
    errs = [np.abs(solve_reference(T_SHORT, "DOP853", r)[0] - ref).max() for r in (1e-4, 1e-6, 1e-8)]
    assert errs[0] > errs[1] > errs[2]


def test_reference_initial_condition_exact():
    x, _ = solve_reference(T_SHORT, "DOP853", 1e-10)
    assert np.array_equal(x[0], X0)


def test_segmentation_restarts_exactly_at_meals():
    # the solution is continuous at t_j and its G-derivative jumps by m_j k
    x, _ = solve_reference(np.array([0.0, 299.999999, 300.0, 300.000001]), "DOP853", 1e-12)
    assert abs(x[1, 2] - x[2, 2]) < 1e-2
    f_left = rhs(300.0 - 1e-9, x[2], NOMINAL, MEAL_T_TRAIN, MEAL_Q_TRAIN)[2]
    f_right = rhs(300.0 + 1e-9, x[2], NOMINAL, MEAL_T_TRAIN, MEAL_Q_TRAIN)[2]
    assert np.isclose(f_right - f_left, 60e3 * NOMINAL["k"], rtol=1e-6)


def test_reference_physiologically_consistent():
    t = dense_grid(1.0)
    x, _ = solve_reference(t, "DOP853", 1e-10)
    assert np.all(x[:, :3] > 0) and np.all(x[:, 3:] >= -1e-9)
    g = x[:, 2] / 100.0  # mg/dl
    assert 60 < g.min() and g.max() < 250


# -- state ordering --------------------------------------------------------------------------
def test_state_ordering_in_rhs():
    assert STATE_NAMES == ("Ip", "Ii", "G", "h1", "h2", "h3")
    x = np.array([40.0, 50.0, 11000.0, 10.0, 20.0, 30.0])
    f = rhs(100.0, x, NOMINAL, MEAL_T_TRAIN, MEAL_Q_TRAIN)
    td = NOMINAL["td"]
    assert np.isclose(f[3], (x[0] - x[3]) / td)
    assert np.isclose(f[4], (x[3] - x[4]) / td)
    assert np.isclose(f[5], (x[4] - x[5]) / td)
    ex = NOMINAL["E"] * (x[0] / NOMINAL["Vp"] - x[1] / NOMINAL["Vi"])
    assert np.isclose(f[1], ex - x[1] / NOMINAL["ti"])


# -- transforms ------------------------------------------------------------------------------
def test_feature_and_ic_output_transform_are_as_documented():
    torch.manual_seed(0)
    m = SBINN(X0, 0.0, T_END, mode="ic")
    t = torch.tensor([[0.0], [5.0], [900.0]])
    s = 0.01 * t
    feats = torch.cat([s] + [torch.sin(j * s) for j in range(1, 6)], dim=1)
    n = m.net.body(feats)
    expected = m.x0 + torch.tanh(t / 10.0) * m.scale * n
    assert torch.allclose(m(t), expected)
    assert torch.equal(m(torch.zeros(1, 1)), m.x0)  # x(0) imposed exactly
    assert not hasattr(m, "x1")


# -- meal input ------------------------------------------------------------------------------
def test_meal_input_values_and_jumps():
    k = NOMINAL["k"]
    assert intake(MEAL_T_TRAIN[0] - 1e-6, MEAL_T_TRAIN, MEAL_Q_TRAIN, k) == 0.0
    assert np.allclose(meal_jump_sizes(), MEAL_Q_TRAIN * k)
    # torch version used in the residual matches numpy, including H(0) = 1/2 at t_j
    t = np.array([0.0, 299.0, 300.0, 301.0, 650.0, 1100.0, 1500.0])
    x = np.tile(X0 + [0, 0, 0, 1, 1, 1], (len(t), 1))
    r = ode_residual_torch(torch.tensor(t[:, None]), torch.tensor(x), torch.zeros(len(t), 6,
                           dtype=torch.float64), dict(NOMINAL), torch.tensor(MEAL_T_TRAIN[None]),
                           torch.tensor(MEAL_Q_TRAIN[None]))
    f = rhs_on_trajectory(t, x)
    assert np.allclose(-r.numpy(), f, rtol=1e-10, atol=1e-10)


# -- residual of the exact solution ----------------------------------------------------------
def test_reference_derivative_matches_rhs_away_from_meals():
    t = np.linspace(400.0, 600.0, 2001)
    x, _ = solve_reference(t, "DOP853", 1e-12)
    dxdt = np.gradient(x, t, axis=0, edge_order=2)
    f = rhs_on_trajectory(t, x)
    rel = np.abs(dxdt - f)[5:-5].max(0) / np.abs(f).max(0)
    assert np.all(rel < 1e-4)


def test_residual_metrics_definitions():
    r = np.array([[1.0, -2, 0, 0, 0, 0], [-3.0, 2, 0, 0, 0, 0]])
    m = residual_metrics(r, np.ones(6), np.ones(6))
    assert np.isclose(m["rms"][0], np.sqrt(5.0)) and np.isclose(m["mean_abs"][0], 2.0)
    assert m["max_abs"][0] == 3.0 and np.isclose(m["weighted_mse_training_units"][1], 4.0)


# -- unseen evaluation grids -----------------------------------------------------------------
def test_unseen_sets_exclude_collocation_points():
    sets = evaluation_sets()
    assert np.array_equal(sets["collocation"], COLLOCATION)
    for name in ("unseen_interior", "unseen_near_meals", "unseen_away_from_meals"):
        t = sets[name]
        assert not is_collocation(t).any()
        assert t.min() > 0.0 and t.max() < T_END
        assert len(np.intersect1d(np.round(t, 6), COLLOCATION)) == 0
    assert len(sets["unseen_near_meals"]) + len(sets["unseen_away_from_meals"]) == len(
        sets["unseen_interior"])


# -- error metrics ---------------------------------------------------------------------------
def test_state_metrics_hand_computed():
    x = np.zeros((4, 6)) + np.array([[1.0], [2.0], [3.0], [4.0]])
    xh = x.copy()
    xh[:, 0] += np.array([1.0, -1.0, 1.0, -1.0])
    m = state_metrics(xh, x, ranges=np.full(6, 3.0))
    assert np.isclose(m["rmse"][0], 1.0) and np.isclose(m["mae"][0], 1.0)
    assert np.isclose(m["max_ae"][0], 1.0) and np.isclose(m["nrmse"][0], 1.0 / 3.0)
    assert np.isclose(m["rel_l2"][0], 2.0 / np.sqrt(30.0))
    assert np.all(m["rmse"][1:] == 0)


# -- no forward supervision ------------------------------------------------------------------
def test_forward_training_uses_no_data_and_no_terminal_state(monkeypatch):
    calls = []
    import sbinn_ultradian.model as model_mod
    monkeypatch.setattr(model_mod, "simulate", lambda *a, **k: calls.append(1))
    cfg = TrainConfig(mode="ic", infer=(), stage1_iters=0, stage2_iters=3, log_every=1, threads=1)
    m, p, hist = train(cfg, t_col=np.arange(0.0, 1800.0, 30.0), x0=X0, meal_t=MEAL_T_TRAIN,
                       meal_q=MEAL_Q_TRAIN)
    assert calls == []                      # no reference solution generated during training
    assert np.all(np.isnan(hist["data"]))  # no data loss term
    assert set(hist["stage"]) == {2}       # no supervised stage 1
    assert p.raw.numel() == 0              # no inferred parameters
    assert not hasattr(m, "x1")            # no terminal-state constraint


def test_forward_run_artifacts_if_present():
    import json
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    cfg_path, ckpt = root / "results/forward_ic/config.json", root / "runs/forward_ic/final.pt"
    if not (cfg_path.exists() and ckpt.exists()):
        pytest.skip("forward_ic artefacts not present")
    cfg = json.loads(cfg_path.read_text())
    assert cfg["problem"] == "forward" and cfg["mode"] == "ic" and cfg["infer"] == []
    st = torch.load(ckpt, map_location="cpu", weights_only=True)
    assert "x1" not in st["model"] and st["params"]["raw"].numel() == 0
    assert torch.equal(st["model"]["x0"].flatten(), torch.tensor(X0, dtype=torch.float32))
