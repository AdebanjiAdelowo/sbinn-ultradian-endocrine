"""Forward sensitivities of the ODE solution with respect to log-parameters.

S[t, s, j] = d x_s(t; theta) / d ln(theta_j), computed by the complex-step method applied to the
whole numerical solution: ln(theta_j) -> ln(theta_j) + i h, h = 1e-20, then Im(x) / h. The
right-hand side (model.rhs) is analytic in the states and parameters (exp, power, rational
functions; the Heaviside factor depends only on real time), so the complex step is exact to
rounding for the discretised solution, with no subtractive cancellation. Validated against
central finite differences in tests and in the sensitivity report.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

from .model import MEAL_Q_TRAIN, MEAL_T_TRAIN, NOMINAL, X0, rhs

H_CS = 1e-20
SCALE = np.array([100.0, 100.0, 1.0e4, 100.0, 100.0, 100.0])


def _solve(params, t_eval, x0, meal_t, meal_q, rtol, dtype):
    t_eval = np.asarray(t_eval, float)
    t0, t1 = float(t_eval[0]), float(t_eval[-1])
    breaks = [t0] + [float(m) for m in meal_t if t0 < m < t1] + [t1]
    out = np.empty((len(t_eval), 6), dtype=dtype)
    y = np.asarray(x0, dtype=dtype)
    for a, b in zip(breaks[:-1], breaks[1:]):
        last = b == t1
        mask = (t_eval >= a) & ((t_eval <= b) if last else (t_eval < b))
        sol = solve_ivp(rhs, (a, b), y, method="DOP853", rtol=rtol, atol=rtol * SCALE,
                        dense_output=True, args=(params, meal_t, meal_q))
        if not sol.success:
            raise RuntimeError(sol.message)
        if mask.any():
            out[mask] = sol.sol(t_eval[mask]).T
        y = sol.sol(b)
    return out


def solve(theta: dict, t_eval, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN, rtol=1e-11):
    p = dict(NOMINAL)
    p.update(theta)
    return _solve(p, t_eval, x0, meal_t, meal_q, rtol, float)


def sensitivities(theta: dict, names, t_eval, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN,
                  rtol=1e-11):
    """Return x (N, 6) and S (N, 6, P) with S = dx/dln(theta_j) for j in names."""
    base = dict(NOMINAL)
    base.update(theta)
    x = _solve(base, t_eval, x0, meal_t, meal_q, rtol, float)
    S = np.empty((len(t_eval), 6, len(names)))
    for j, n in enumerate(names):
        p = dict(base)
        p[n] = base[n] * np.exp(1j * H_CS)
        S[:, :, j] = _solve(p, t_eval, x0, meal_t, meal_q, rtol, complex).imag / H_CS
    return x, S


def fd_sensitivity(theta: dict, name, t_eval, h=1e-4, rtol=1e-12, **kw):
    """Central finite difference d x / d ln(theta_name) (validation only)."""
    p_plus, p_minus = dict(theta), dict(theta)
    p_plus[name] = theta[name] * np.exp(h)
    p_minus[name] = theta[name] * np.exp(-h)
    return (solve(p_plus, t_eval, rtol=rtol, **kw) - solve(p_minus, t_eval, rtol=rtol, **kw)) / (2 * h)
