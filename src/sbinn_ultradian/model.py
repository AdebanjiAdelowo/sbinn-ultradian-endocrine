"""Ultradian glucose-insulin model (Sturis et al. 1991), as stated in S4 Text of
Yazdani, Lu, Raissi, Karniadakis (2020), PLoS Comput Biol 16(11): e1007575.

State x = [Ip, Ii, G, h1, h2, h3]. Ip and Ii are insulin amounts (mU) in the
plasma and remote compartments, G is the glucose amount (mg), h1..h3 are a
three-stage delay filter on Ip. Concentrations follow by dividing by the
compartment volume (litres), e.g. Ip/Vp in mU/l.

Nominal values follow the authors' reference implementation
(github.com/lu-group/sbinn, sbinn/data_generation.py). Note Um = 90, which is
consistent with Um/C3 = 0.9 in Table 5 of the paper.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.integrate import solve_ivp

STATE_NAMES = ("Ip", "Ii", "G", "h1", "h2", "h3")

NOMINAL = {
    "Vp": 3.0,
    "Vi": 11.0,
    "Vg": 10.0,
    "E": 0.2,
    "tp": 6.0,
    "ti": 100.0,
    "td": 12.0,
    "k": 1.0 / 120.0,
    "Rm": 209.0,
    "a1": 6.6,
    "C1": 300.0,
    "C2": 144.0,
    "C3": 100.0,
    "C4": 80.0,
    "C5": 26.0,
    "Ub": 72.0,
    "U0": 4.0,
    "Um": 90.0,
    "Rg": 180.0,
    "alpha": 7.5,
    "beta": 1.772,
}

# x(0) = [12 uU/ml * Vp, 4 uU/ml * Vi, 110 mg/dl * Vg (in dl), 0, 0, 0]
X0 = np.array([12.0 * 3.0, 4.0 * 11.0, 110.0 * 100.0, 0.0, 0.0, 0.0])

# Nutrition events (min, mg). The 2000-min event is only used for forecasting.
MEAL_T_TRAIN = np.array([300.0, 650.0, 1100.0])
MEAL_Q_TRAIN = np.array([60e3, 40e3, 50e3])
MEAL_T_ALL = np.array([300.0, 650.0, 1100.0, 2000.0])
MEAL_Q_ALL = np.array([60e3, 40e3, 50e3, 100e3])


def intake(t, meal_t, meal_q, k):
    """Nutritional driver IG(t) = sum_j m_j k exp(k (t_j - t)) H(t - t_j), mg/min."""
    t = np.asarray(t, dtype=float)
    dt = t[..., None] - np.asarray(meal_t, dtype=float)
    on = np.heaviside(dt, 0.5)
    return np.sum(np.asarray(meal_q) * k * np.exp(-k * np.clip(dt, 0.0, None)) * on, axis=-1)


def rhs(t, x, p, meal_t, meal_q):
    """Right-hand side of Eq. (S6), numpy version. p is a dict of parameters."""
    Ip, Ii, G, h1, h2, h3 = x
    f1 = p["Rm"] / (1.0 + np.exp(-G / (p["Vg"] * p["C1"]) + p["a1"]))
    f2 = p["Ub"] * (1.0 - np.exp(-G / (p["C2"] * p["Vg"])))
    kappa = (1.0 / p["Vi"] + 1.0 / (p["E"] * p["ti"])) / p["C4"]
    f3 = (p["U0"] + p["Um"] / (1.0 + (kappa * Ii) ** (-p["beta"]))) / (p["C3"] * p["Vg"])
    f4 = p["Rg"] / (1.0 + np.exp(p["alpha"] * (h3 / (p["C5"] * p["Vp"]) - 1.0)))
    IG = intake(t, meal_t, meal_q, p["k"])
    ex = p["E"] * (Ip / p["Vp"] - Ii / p["Vi"])
    return np.array(
        [
            f1 - ex - Ip / p["tp"],
            ex - Ii / p["ti"],
            f4 + IG - f2 - f3 * G,
            (Ip - h1) / p["td"],
            (h1 - h2) / p["td"],
            (h2 - h3) / p["td"],
        ]
    )


@dataclass
class Simulation:
    t: np.ndarray
    x: np.ndarray  # shape (len(t), 6)
    params: dict = field(default_factory=dict)


def simulate(t_eval, params=None, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN,
             rtol=1e-10, atol=1e-8) -> Simulation:
    """High-accuracy reference solution. Integration is split at meal times so the
    solver never steps across the jump in IG(t)."""
    p = dict(NOMINAL)
    if params:
        p.update(params)
    t_eval = np.asarray(t_eval, dtype=float)
    t0, t1 = float(t_eval[0]), float(t_eval[-1])
    breaks = [t0] + [float(m) for m in meal_t if t0 < m < t1] + [t1]
    xs, y = [], np.asarray(x0, dtype=float)
    for a, b in zip(breaks[:-1], breaks[1:]):
        last = b == t1
        mask = (t_eval >= a) & ((t_eval <= b) if last else (t_eval < b))
        sol = solve_ivp(rhs, (a, b), y, method="LSODA", t_eval=t_eval[mask], dense_output=True,
                        rtol=rtol, atol=atol, args=(p, meal_t, meal_q))
        if not sol.success:
            raise RuntimeError(sol.message)
        if mask.any():
            xs.append(sol.y.T)
        y = sol.sol(b)
    return Simulation(t=t_eval, x=np.vstack(xs), params=p)
