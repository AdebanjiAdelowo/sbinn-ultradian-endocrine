import json, math, sys
import numpy as np
import torch
from sbinn_ultradian.model import NOMINAL
from sbinn_ultradian.sbinn import TEST1_PARAMS, TEST2_PARAMS, BoundedParams, param_range, initial_guess

f32 = np.float32
def ref_transform(name, raw):
    raw = f32(raw); th = f32(np.tanh(raw))
    special = {"E": (0.1, 0.1, 0.1), "tp": (2, 4, None), "ti": (40, 60, None), "td": (25/6, 25/3, None)}
    if name == "E":  return f32((th + 1) * f32(0.1) + f32(0.1)), (0.1, 0.3)
    if name == "tp": return f32((th + 1) * 2 + 4), (4.0, 8.0)
    if name == "ti": return f32((th + 1) * 40 + 60), (60.0, 140.0)
    if name == "td": return f32((th + 1) * f32(25/6) + f32(25/3)), (25/3, 50/3)
    v = {"k": 0.0083, "Rm": 209, "a1": 6.6, "C1": 300, "C2": 144, "C4": 80, "C5": 26, "Ub": 72,
         "U0": 4, "Um": 90, "Rg": 180, "alpha": 7.5, "beta": 1.772}[name]
    low, up = f32(v * 0.2), f32(v * 1.8); l = f32((up - low) / 2)
    return f32(l * th + l + low), (v * 0.2, v * 1.8)

rows = []
for n in TEST1_PARAMS:
    init, (lo, hi) = ref_transform(n, 0.0)
    truth = NOMINAL[n]
    rows.append(dict(name=n, truth=truth, ref_lo=lo, ref_hi=hi, ref_init=float(init),
                     ref_abs=abs(float(init) - truth), ref_rel=abs(float(init) - truth) / truth))
# this project, center init (float64 params; residual sees float32 cast)
bp = BoundedParams(TEST1_PARAMS)
v = bp.values().detach().numpy()
for r, val in zip(rows, v):
    lo, hi = param_range(r["name"])
    r.update(our_lo=lo, our_hi=hi, our_init=float(val), our_init_f32=float(np.float32(val)),
             our_abs=abs(float(val) - r["truth"]), our_rel=abs(float(val) - r["truth"]) / r["truth"])
# this project, random init seeds used by the queued runs
for seed in (0, 1):
    g = initial_guess(TEST1_PARAMS, "random", np.random.default_rng(seed))
    for r in rows:
        r[f"rand_s{seed}"] = g[r["name"]]
        r[f"rand_s{seed}_rel"] = abs(g[r["name"]] - r["truth"]) / r["truth"]
t2 = initial_guess(TEST2_PARAMS, "random", np.random.default_rng(0))
json.dump(dict(rows=rows, test2_seed0={k: (v, abs(v-NOMINAL[k])/NOMINAL[k]) for k, v in t2.items()},
               test2_ranges={k: param_range(k) for k in TEST2_PARAMS}), sys.stdout, indent=1)
