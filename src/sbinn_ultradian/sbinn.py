"""SBINN (systems-biology-informed neural network) for the ultradian model, in PyTorch.

Architecture follows Yazdani et al. (2020) and the authors' reference code:
input t (min) -> feature layer [t~, sin t~, ..., sin 5t~] with t~ = 0.01 t
-> 3 x 128 swish fully connected layers -> 6 outputs -> output transform.

Two output transforms are provided:
* "endpoints" (paper / reference code): the full state is known at T0 and T1
  (the auxiliary loss of Eq. 6, imposed as a hard constraint):
      x(t) = linear(t) + tanh(t - T0) tanh(T1 - t) * s * N(t)
* "ic" (pure forward problem): only x(0) is imposed:
      x(t) = x0 + tanh((t - T0) / tau) * s * N(t)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.func import jvp

from .model import NOMINAL

# Search ranges. The first four follow the reference implementation; every other
# inferred parameter uses (0.2 x, 1.8 x) around its nominal value x.
SPECIAL_RANGES = {
    "E": (0.1, 0.3),
    "tp": (4.0, 8.0),
    "ti": (60.0, 140.0),
    "td": (25.0 / 3.0, 50.0 / 3.0),
}
TEST1_PARAMS = ("E", "tp", "ti", "td", "k", "Rm", "a1", "C1", "C2", "C4", "C5",
                "Ub", "U0", "Um", "Rg", "alpha", "beta")
TEST2_PARAMS = ("Vp", "Vi", "Vg") + TEST1_PARAMS


def param_range(name: str) -> tuple[float, float]:
    if name in SPECIAL_RANGES:
        return SPECIAL_RANGES[name]
    v = NOMINAL[name]
    return 0.2 * v, 1.8 * v


class BoundedParams(nn.Module):
    """Each inferred parameter p = lo + (hi - lo) (tanh(r) + 1) / 2, r unconstrained."""

    def __init__(self, names, init=None):
        super().__init__()
        self.names = tuple(names)
        ranges = [param_range(n) for n in self.names]
        lo = [r[0] for r in ranges]
        hi = [r[1] for r in ranges]
        self.register_buffer("lo", torch.tensor(lo, dtype=torch.float64))
        self.register_buffer("hi", torch.tensor(hi, dtype=torch.float64))
        raw = torch.zeros(len(self.names), dtype=torch.float64)
        if init is not None:
            for i, n in enumerate(self.names):
                if n in init:
                    u = (init[n] - lo[i]) / (hi[i] - lo[i]) * 2.0 - 1.0
                    raw[i] = math.atanh(float(np.clip(u, -0.999, 0.999)))
        self.raw = nn.Parameter(raw)

    def values(self) -> torch.Tensor:
        return self.lo + (self.hi - self.lo) * (torch.tanh(self.raw) + 1.0) / 2.0

    def as_dict(self, fixed: dict) -> dict:
        out = dict(fixed)
        for n, v in zip(self.names, self.values()):
            out[n] = v
        return out

    def snapshot(self) -> dict:
        return {n: float(v) for n, v in zip(self.names, self.values().detach())}


class FeatureFNN(nn.Module):
    def __init__(self, width=128, depth=3, n_out=6, t_scale=0.01, n_sin=5):
        super().__init__()
        self.t_scale = t_scale
        self.n_sin = n_sin
        layers, d_in = [], 1 + n_sin
        for _ in range(depth):
            lin = nn.Linear(d_in, width)
            layers += [lin, nn.SiLU()]
            d_in = width
        layers.append(nn.Linear(d_in, n_out))
        self.body = nn.Sequential(*layers)
        for m in self.body:
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, t):
        s = self.t_scale * t
        feats = [s] + [torch.sin(j * s) for j in range(1, self.n_sin + 1)]
        return self.body(torch.cat(feats, dim=1))


class SBINN(nn.Module):
    def __init__(self, x0, T0, T1, mode="endpoints", x1=None, out_scale=None, tau=10.0,
                 width=128, depth=3):
        super().__init__()
        self.net = FeatureFNN(width=width, depth=depth)
        self.mode = mode
        self.T0, self.T1, self.tau = float(T0), float(T1), float(tau)
        self.register_buffer("x0", torch.as_tensor(x0, dtype=torch.float32).reshape(1, -1))
        if mode == "endpoints":
            if x1 is None:
                raise ValueError("endpoints mode needs x(T1)")
            self.register_buffer("x1", torch.as_tensor(x1, dtype=torch.float32).reshape(1, -1))
            default = [1.0, 1.0, 1e2, 1.0, 1.0, 1.0]
        elif mode == "ic":
            default = [100.0, 100.0, 3000.0, 100.0, 100.0, 100.0]
        else:
            raise ValueError(mode)
        s = default if out_scale is None else out_scale
        self.register_buffer("scale", torch.as_tensor(s, dtype=torch.float32).reshape(1, -1))

    def forward(self, t):
        y = self.net(t) * self.scale
        if self.mode == "endpoints":
            w = (t - self.T0) / (self.T1 - self.T0)
            lin = self.x0 + w * (self.x1 - self.x0)
            return lin + torch.tanh(t - self.T0) * torch.tanh(self.T1 - t) * y
        return self.x0 + torch.tanh((t - self.T0) / self.tau) * y

    def value_and_dt(self, t):
        """x(t) and dx/dt in a single forward-mode pass (all six outputs at once)."""
        return jvp(self.forward, (t,), (torch.ones_like(t),))


def ode_residual_torch(t, x, dxdt, p, meal_t, meal_q):
    """Residual dx/dt - f(x, t; p) of Eq. (S6), torch version. p maps names to tensors/floats."""
    Ip, Ii, G, h1, h2, h3 = (x[:, i:i + 1] for i in range(6))
    f1 = p["Rm"] * torch.sigmoid(G / (p["Vg"] * p["C1"]) - p["a1"])
    f2 = p["Ub"] * (1.0 - torch.exp(-G / (p["Vg"] * p["C2"])))
    kappa = (1.0 / p["Vi"] + 1.0 / (p["E"] * p["ti"])) / p["C4"]
    f3 = (p["U0"] + p["Um"] / (1.0 + torch.clamp(kappa * Ii, min=1e-3) ** (-p["beta"]))) / (
        p["Vg"] * p["C3"])
    f4 = p["Rg"] * torch.sigmoid(p["alpha"] * (1.0 - h3 / (p["Vp"] * p["C5"])))
    dt = t - meal_t  # (N, n_meals)
    IG = torch.sum(0.5 * meal_q * p["k"] * torch.exp(-p["k"] * dt) * (torch.sign(dt) + 1.0),
                   dim=1, keepdim=True)
    ex = p["E"] * (Ip / p["Vp"] - Ii / p["Vi"])
    rhs = torch.cat(
        [f1 - ex - Ip / p["tp"], ex - Ii / p["ti"], f4 + IG - f2 - f3 * G,
         (Ip - h1) / p["td"], (h1 - h2) / p["td"], (h2 - h3) / p["td"]], dim=1)
    return dxdt - rhs


@dataclass
class TrainConfig:
    mode: str = "endpoints"            # "endpoints" (paper) or "ic" (pure forward)
    infer: tuple = TEST1_PARAMS        # empty tuple -> forward problem with known parameters
    init: str = "center"               # "center" (reference code), "random", or "nominal"
    stage1_iters: int = 10_000         # data-only pretraining (Step 1 in the paper)
    stage2_iters: int = 600_000        # joint training (Step 2)
    lr: float = 1e-3
    lr_decay_every: int = 0            # 0 -> constant learning rate (as in the paper)
    lr_decay: float = 0.5
    w_ode: tuple = (1.0, 1.0, 1e-2, 1.0, 1.0, 1.0)
    w_data: float = 1e-2
    seed: int = 0
    log_every: int = 1000
    threads: int = 4
    extra: dict = field(default_factory=dict)


def initial_guess(names, how, rng):
    if how == "center":
        return None
    if how == "nominal":
        return {n: NOMINAL[n] for n in names}
    if how == "random":
        # uniform in the inner 80% of each range, so no guess starts at a bound
        out = {}
        for n in names:
            lo, hi = param_range(n)
            u = rng.uniform(0.1, 0.9)
            out[n] = lo + u * (hi - lo)
        return out
    raise ValueError(how)


def train(cfg: TrainConfig, t_col, x0, meal_t, meal_q, t_obs=None, g_obs=None, x1=None,
          callback=None):
    """Train an SBINN. Returns (model, params_module, history dict)."""
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_num_threads(cfg.threads)

    T0, T1 = float(t_col[0]), float(t_col[-1])
    model = SBINN(x0, T0, T1, mode=cfg.mode, x1=x1)
    guess = initial_guess(cfg.infer, cfg.init, rng)
    params = BoundedParams(cfg.infer, init=guess)
    fixed = {k: v for k, v in NOMINAL.items() if k not in cfg.infer}

    tc = torch.as_tensor(np.asarray(t_col, dtype=np.float32).reshape(-1, 1))
    mt = torch.as_tensor(np.asarray(meal_t, dtype=np.float32).reshape(1, -1))
    mq = torch.as_tensor(np.asarray(meal_q, dtype=np.float32).reshape(1, -1))
    w_ode = torch.as_tensor(cfg.w_ode, dtype=torch.float32)
    have_data = t_obs is not None
    if have_data:
        to = torch.as_tensor(np.asarray(t_obs, dtype=np.float32).reshape(-1, 1))
        go = torch.as_tensor(np.asarray(g_obs, dtype=np.float32).reshape(-1, 1))

    def losses():
        out = {}
        if have_data:
            out["data"] = torch.mean((model(to)[:, 2:3] - go) ** 2)
        x, dxdt = model.value_and_dt(tc)
        p = {k: (v.float() if torch.is_tensor(v) else v) for k, v in params.as_dict(fixed).items()}
        r = ode_residual_torch(tc, x, dxdt, p, mt, mq)
        out["ode"] = torch.mean(r ** 2, dim=0)  # per-state
        return out

    hist = {"it": [], "stage": [], "data": [], "ode": [], "total": [], "params": []}

    def run_stage(stage, iters, opt_params, use_ode):
        opt = torch.optim.Adam(opt_params, lr=cfg.lr)
        sched = (torch.optim.lr_scheduler.StepLR(opt, cfg.lr_decay_every, cfg.lr_decay)
                 if cfg.lr_decay_every else None)
        for it in range(iters + 1):
            opt.zero_grad(set_to_none=True)
            L = losses()
            ode_term = torch.sum(w_ode * L["ode"])
            data_term = cfg.w_data * L["data"] if have_data else torch.zeros(())
            total = data_term + (ode_term if use_ode else 0.0)
            if it % cfg.log_every == 0 or it == iters:
                hist["it"].append(it)
                hist["stage"].append(stage)
                hist["data"].append(float(L["data"].detach()) if have_data else float("nan"))
                hist["ode"].append(L["ode"].detach().tolist())
                hist["total"].append(float(total.detach()))
                hist["params"].append(params.snapshot())
                if callback:
                    callback(stage, it, hist)
            if it == iters:
                break
            total.backward()
            opt.step()
            if sched:
                sched.step()

    if have_data and cfg.stage1_iters > 0:
        run_stage(1, cfg.stage1_iters, list(model.parameters()), use_ode=False)
    stage2 = list(model.parameters()) + ([params.raw] if len(cfg.infer) else [])
    run_stage(2, cfg.stage2_iters, stage2, use_ode=True)
    return model, params, hist
