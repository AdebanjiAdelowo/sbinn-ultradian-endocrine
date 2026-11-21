"""Numerical equivalence of a (new) Python environment with the one that produced the results.

    <python> scripts/env_equivalence_check.py <out.json>

Checks (all bitwise):
 1. forward_ic: replay the first 2,000 iterations; per-state losses equal results/forward_ic/history.json.
 2. m3B_t1_random_s0: replay the first 2,000 stage-1 iterations; history equals the run's history.
 3. m3B_t1_random_s0: resume a scratch copy of the stage-2 iteration-595,000 checkpoint, train to
    600,000, and compare every tensor, the history and the counters with the original final checkpoint.
 4. Predictions of the original final checkpoints of A to D on t = 0..1799 (saved as .npy next to
    the JSON so two environments can be compared).
Never writes into results/ or runs/ of the original runs.
"""
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import make_data  # noqa: E402
from sbinn_ultradian import checkpoint as ck  # noqa: E402
from sbinn_ultradian.model import MEAL_Q_TRAIN, MEAL_T_TRAIN, X0  # noqa: E402
from sbinn_ultradian.sbinn import SBINN, TEST1_PARAMS, TrainConfig, train  # noqa: E402

out_path = Path(sys.argv[1])
res = {"python": sys.version, "prefix": sys.prefix, "torch": torch.__version__,
       "numpy": np.__version__}
t, sim, idx, g = make_data(360, 0.0, 0)
inv = dict(t_col=t, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN, t_obs=t[idx], g_obs=g,
           x1=sim.x[-1])

# 1. forward replay
h_ref = json.loads((ROOT / "results/forward_ic/history.json").read_text())
a = time.time()
_, _, h = train(TrainConfig(mode="ic", infer=(), stage1_iters=0, stage2_iters=2000,
                            lr_decay_every=50000, seed=0, threads=4, log_every=1000),
                t_col=t, x0=X0, meal_t=MEAL_T_TRAIN, meal_q=MEAL_Q_TRAIN)
res["forward_replay_2000"] = {"bitwise_equal": all(h["ode"][i] == h_ref["ode"][i] for i in range(3)),
                              "wall_s": time.time() - a}

# 2. inverse stage-1 replay (B)
fin_B = ck.load(ROOT / "runs/m3B_t1_random_s0/checkpoints" / ck.FINAL)
a = time.time()
_, _, h = train(TrainConfig(infer=TEST1_PARAMS, init="random", seed=0, stage1_iters=2000,
                            stage2_iters=0, threads=4, log_every=1000), **inv)
hb = fin_B["history"]
res["inverse_stage1_replay_2000"] = {
    "bitwise_equal": all(h["data"][i] == hb["data"][i] and h["ode"][i] == hb["ode"][i]
                         and h["params"][i] == hb["params"][i] for i in range(3)),
    "wall_s": time.time() - a}

# 3. stage-2 resume 595k -> 600k on a scratch copy, compare with the original final checkpoint
src = ROOT / "runs/m3B_t1_random_s0/checkpoints"
with tempfile.TemporaryDirectory(dir=ROOT / "runs") as tmp:
    for f in ("ckpt_periodic_s2_it0595000", "ckpt_stage1_end"):
        for ext in (".pt", ".json"):
            shutil.copy2(src / f"{f}{ext}", Path(tmp) / f"{f}{ext}")
    a = time.time()
    msgs = []
    train(TrainConfig(infer=TEST1_PARAMS, init="random", seed=0, stage1_iters=10000,
                      stage2_iters=600000, threads=4, log_every=1000, ckpt_dir=tmp,
                      ckpt_every_iters=10**9, ckpt_every_seconds=1e12), **inv, log=msgs.append)
    new = ck.load(Path(tmp) / ck.FINAL)
    eq = {"model": all(torch.equal(new["model"][k], fin_B["model"][k]) for k in new["model"]),
          "params": torch.equal(new["params"]["raw"], fin_B["params"]["raw"]),
          "optimizer": all(torch.equal(torch.as_tensor(new["optimizer"]["state"][i][k]),
                                       torch.as_tensor(fin_B["optimizer"]["state"][i][k]))
                           for i in new["optimizer"]["state"] for k in new["optimizer"]["state"][i]),
          "history": json.dumps(new["history"], sort_keys=True) == json.dumps(fin_B["history"], sort_keys=True),
          "steps": new["runtime"]["steps_executed"] == fin_B["runtime"]["steps_executed"]}
    eq["all_bitwise_equal"] = all(eq.values())
    res["stage2_resume_595k_to_600k"] = {**eq, "log": msgs, "wall_s": time.time() - a}

# 4. predictions of the four final checkpoints
preds = {}
for k, name in {"A": "m3A_t1_center", "B": "m3B_t1_random_s0", "C": "m3C_t1_random_s1",
                "D": "m3D_t2_random_s0"}.items():
    pl = ck.load(ROOT / f"runs/{name}/checkpoints" / ck.FINAL)
    m = SBINN(X0, 0.0, 1799.0, mode="endpoints", x1=pl["normalization"]["x1"].double().numpy().ravel())
    m.load_state_dict(pl["model"])
    with torch.no_grad():
        preds[k] = m(torch.as_tensor(t, dtype=torch.float32).reshape(-1, 1)).numpy()
np.savez(out_path.with_suffix(".npz"), **preds)
out_path.write_text(json.dumps(res, indent=1, default=str))
print(json.dumps({k: (v.get("all_bitwise_equal", v.get("bitwise_equal")) if isinstance(v, dict) else v)
                  for k, v in res.items()}, indent=1))
