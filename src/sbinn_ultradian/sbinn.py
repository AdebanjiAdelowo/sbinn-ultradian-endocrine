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
    # --- fault tolerance (do not affect the arithmetic of training) ---
    ckpt_dir: str | None = None        # None -> no checkpoints, no resume
    ckpt_every_iters: int = 5000
    ckpt_every_seconds: float = 300.0
    keep_periodic: int = 3
    resume: bool = True
    stop_at: tuple | None = None       # (stage, it): abort before iteration `it` (testing only)
    extend_from: str | None = None     # final checkpoint of a finished run to continue to a
                                       # larger stage2_iters (identical settings otherwise)


class SimulatedInterruption(RuntimeError):
    """Raised by train() when cfg.stop_at is reached (used to test recovery)."""


# Fields of TrainConfig that define the experiment (must match to resume).
_FINGERPRINT_FIELDS = ("mode", "infer", "init", "stage1_iters", "stage2_iters", "lr",
                       "lr_decay_every", "lr_decay", "w_ode", "w_data", "seed", "log_every",
                       "threads")


def run_fingerprint(cfg, t_col, x0, meal_t, meal_q, t_obs, g_obs, x1):
    from . import checkpoint as ck
    fp = {f: (list(getattr(cfg, f)) if isinstance(getattr(cfg, f), tuple) else getattr(cfg, f))
          for f in _FINGERPRINT_FIELDS}
    fp.update({"t_col": ck.array_hash(t_col), "x0": ck.array_hash(x0), "x1": ck.array_hash(x1),
               "meal_t": ck.array_hash(meal_t), "meal_q": ck.array_hash(meal_q),
               "t_obs": ck.array_hash(t_obs), "g_obs": ck.array_hash(g_obs),
               "sources": ck.source_hashes(), "torch": torch.__version__})
    return fp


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
          callback=None, log=None):
    """Train an SBINN. Returns (model, params_module, history dict).

    With cfg.ckpt_dir set, checkpoints are written every cfg.ckpt_every_iters iterations or
    cfg.ckpt_every_seconds seconds (whichever comes first), at the stage-1/stage-2 transition and
    at completion, and training resumes from the most advanced valid checkpoint if cfg.resume.
    A checkpoint labelled (stage, it) holds the state *before* iteration `it` of that stage is
    computed, so resuming re-enters the loop at exactly that iteration.
    """
    import time
    from pathlib import Path

    from . import checkpoint as ck

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    torch.set_num_threads(cfg.threads)

    T0, T1 = float(t_col[0]), float(t_col[-1])
    model = SBINN(x0, T0, T1, mode=cfg.mode, x1=x1)
    guess = initial_guess(cfg.infer, cfg.init, rng)
    params = BoundedParams(cfg.infer, init=guess)
    fixed = {k: v for k, v in NOMINAL.items() if k not in cfg.infer}
    initial_params = params.snapshot()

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
    ckpt_dir = Path(cfg.ckpt_dir) if cfg.ckpt_dir else None
    fp = (run_fingerprint(cfg, t_col, x0, meal_t, meal_q, t_obs, g_obs, x1)
          if (ckpt_dir or cfg.extend_from) else None)
    runtime = {"elapsed_s": 0.0, "sessions": [], "steps_executed": 0}
    session_start = time.time()
    t_mono = time.monotonic()

    def elapsed():
        return runtime["elapsed_s"] + (time.monotonic() - t_mono)

    stages = []
    if have_data and cfg.stage1_iters > 0:
        stages.append((1, cfg.stage1_iters, False))
    stages.append((2, cfg.stage2_iters, True))

    # ---------------- resume ----------------
    resume_from = None
    if ckpt_dir and cfg.resume:
        payload, path = ck.latest_valid(ckpt_dir, fp, log=log)
        if payload is not None:
            resume_from = (payload, path)
            model.load_state_dict(payload["model"], strict=True)
            params.load_state_dict(payload["params"], strict=True)
            hist = payload["history"]
            runtime = payload["runtime"]
            initial_params = payload["initial_params"]
            if log:
                log(f"resumed from {path.name}: stage {payload['stage']} it {payload['it']}")
    extension = None
    if resume_from is None and cfg.extend_from:
        payload = ck.load(cfg.extend_from)          # integrity checked; fingerprint below
        old_fp = payload["fingerprint"]
        diff = sorted(k for k in set(fp or {}) | set(old_fp)
                      if (fp or {}).get(k) != old_fp.get(k) and k not in ("stage2_iters", "sources"))
        if payload["kind"] != "final" or payload["stage"] != 2:
            raise ck.CheckpointError("extend_from must be the final checkpoint of a finished run")
        if diff:
            raise ck.CheckpointError(f"extend_from: incompatible settings {diff}")
        if cfg.stage2_iters <= payload["it"]:
            raise ck.CheckpointError("extend_from: stage2_iters must exceed the finished run's")
        model.load_state_dict(payload["model"], strict=True)
        params.load_state_dict(payload["params"], strict=True)
        hist = payload["history"]
        # drop the entry logged at the finished run's last iteration; it is recomputed from the
        # identical state when the loop re-enters that iteration
        if hist["stage"] and (hist["stage"][-1], hist["it"][-1]) == (2, payload["it"]):
            for key in ("it", "stage", "data", "ode", "total", "params"):
                hist[key].pop()
        runtime = payload["runtime"]
        initial_params = payload["initial_params"]
        extension = payload
        if log:
            log(f"extending {cfg.extend_from} from stage 2 it {payload['it']} to {cfg.stage2_iters}; "
                f"source hashes {'unchanged' if old_fp['sources'] == fp['sources'] else 'changed'}")
    hist.setdefault("grad", [])
    runtime["sessions"].append({"started_unix": session_start,
                                "resumed_from": resume_from[1].name if resume_from else None,
                                "extended_from": str(cfg.extend_from) if extension else None})

    def payload_for(stage, it, opt, sched, kind):
        return {"schema": ck.SCHEMA_VERSION, "kind": kind, "stage": stage, "it": it,
                "model": model.state_dict(), "params": params.state_dict(),
                "optimizer": opt.state_dict() if opt is not None else None,
                "scheduler": sched.state_dict() if sched is not None else None,
                "rng": ck.rng_state(rng), "history": hist, "initial_params": initial_params,
                "runtime": {**runtime, "elapsed_s": elapsed()}, "fingerprint": fp,
                "config": {f: getattr(cfg, f) for f in _FINGERPRINT_FIELDS},
                "normalization": {"x0": model.x0.clone(), "scale": model.scale.clone(),
                                  "x1": getattr(model, "x1", None),
                                  "t_scale": model.net.t_scale, "T0": model.T0, "T1": model.T1}}

    def run_stage(stage, iters, opt_params, use_ode, start_it, opt_state, sched_state):
        opt = torch.optim.Adam(opt_params, lr=cfg.lr)
        sched = (torch.optim.lr_scheduler.StepLR(opt, cfg.lr_decay_every, cfg.lr_decay)
                 if cfg.lr_decay_every else None)
        if opt_state is not None:
            opt.load_state_dict(opt_state)
        if sched_state is not None and sched is not None:
            sched.load_state_dict(sched_state)
        last_ck_it, last_ck_time = start_it, time.monotonic()
        for it in range(start_it, iters + 1):
            if cfg.stop_at is not None and tuple(cfg.stop_at) == (stage, it):
                raise SimulatedInterruption(f"stop_at {cfg.stop_at}")
            if ckpt_dir and 0 < it < iters and it != start_it and (
                    it - last_ck_it >= cfg.ckpt_every_iters
                    or time.monotonic() - last_ck_time >= cfg.ckpt_every_seconds):
                ck.save(ckpt_dir / f"ckpt_periodic_s{stage}_it{it:07d}.pt",
                        payload_for(stage, it, opt, sched, "periodic"))
                ck.prune_periodic(ckpt_dir, cfg.keep_periodic)
                last_ck_it, last_ck_time = it, time.monotonic()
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
            if it % cfg.log_every == 0 and use_ode and params.raw.grad is not None:
                with torch.no_grad():   # logging only: reads gradients, changes nothing
                    th = torch.tanh(params.raw)
                    dth = (params.hi - params.lo) * (1 - th ** 2) / 2
                    g_log = params.raw.grad * params.values() / dth
                    g_net = torch.sqrt(sum((q.grad ** 2).sum() for q in model.parameters()))
                hist["grad"].append([stage, it, float(g_log.norm()), float(g_net)])
            opt.step()
            if sched:
                sched.step()
            runtime["steps_executed"] += 1
        return opt, sched

    # Where to start: (stage, it) and saved optimizer/scheduler states.
    start_stage, start_it, opt_state, sched_state = stages[0][0], 0, None, None
    if resume_from is None and extension is not None:
        start_stage, start_it = 2, extension["it"]
        opt_state, sched_state = extension["optimizer"], extension["scheduler"]
        ck.set_rng_state(extension["rng"], rng)
    if resume_from is not None:
        pl = resume_from[0]
        if pl["kind"] == "final":
            if log:
                log("final checkpoint found: training already complete")
            return model, params, hist
        start_stage, start_it = pl["stage"], pl["it"]
        opt_state, sched_state = pl["optimizer"], pl["scheduler"]
        ck.set_rng_state(pl["rng"], rng)

    opt = sched = None
    for stage, iters, use_ode in stages:
        if stage < start_stage:
            continue
        if stage == 2:
            opt_params = list(model.parameters()) + ([params.raw] if len(cfg.infer) else [])
        else:
            opt_params = list(model.parameters())
        s_it = start_it if stage == start_stage else 0
        o_st = opt_state if stage == start_stage else None
        s_st = sched_state if stage == start_stage else None
        opt, sched = run_stage(stage, iters, opt_params, use_ode, s_it, o_st, s_st)
        if stage == 1 and ckpt_dir:
            # transition: stage 2 starts with a fresh optimizer (as without checkpointing)
            ck.save(ckpt_dir / ck.STAGE1_END, payload_for(2, 0, None, None, "stage_transition"))

    if ckpt_dir:
        ck.save(ckpt_dir / ck.FINAL, payload_for(stages[-1][0], stages[-1][1], opt, sched, "final"))
    return model, params, hist
