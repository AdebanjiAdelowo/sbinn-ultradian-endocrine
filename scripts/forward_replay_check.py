"""Short determinism check: replay the first N iterations of forward_ic with the identical
configuration (seed 0, 4 threads, lr schedule) and compare against the logged history.
Writes results/validation/forward/replay_check.json. Not a training run (no checkpoint saved)."""
import json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sbinn_ultradian.model import MEAL_Q_TRAIN, MEAL_T_TRAIN, X0  # noqa: E402
from sbinn_ultradian.sbinn import TrainConfig, train  # noqa: E402

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
cfg_run = json.loads((ROOT / "results/forward_ic/config.json").read_text())
hist_run = json.loads((ROOT / "results/forward_ic/history.json").read_text())
cfg = TrainConfig(mode="ic", infer=(), stage1_iters=0, stage2_iters=N, lr=cfg_run["lr"],
                  lr_decay_every=cfg_run["lr_decay_every"], seed=cfg_run["seed"],
                  threads=cfg_run["threads"], log_every=cfg_run["log_every"])
t0 = time.perf_counter()
_, _, h = train(cfg, t_col=np.arange(0, 1800, 1.0), x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN)
wall = time.perf_counter() - t0
rows = []
for it, ode in zip(h["it"], h["ode"]):
    j = hist_run["it"].index(it)
    a, b = np.array(ode), np.array(hist_run["ode"][j])
    rows.append({"it": it, "replay": ode, "logged": hist_run["ode"][j],
                 "bitwise_equal": bool(np.array_equal(a, b)),
                 "max_rel_diff": float(np.max(np.abs(a - b) / np.abs(b)))})
out = {"iterations_replayed": N, "threads": cfg.threads, "wall_s": wall, "ms_per_iter": 1e3 * wall / N,
       "comparison": rows}
(ROOT / "results/validation/forward/replay_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps({k: v for k, v in out.items() if k != "comparison"}),
      [(r["it"], r["bitwise_equal"], r["max_rel_diff"]) for r in rows])
