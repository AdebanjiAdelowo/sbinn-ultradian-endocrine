"""Limited profile analysis for C2 and tp with the ODE model (Milestone 4, PROFILE_ANALYSIS.md).

    python scripts/profile_analysis.py [--workers 3] [--quick]

Synthetic, noise-free data: the 362 glucose observations of the inverse experiments.
For each fixed value of the profiled parameter, the other 16 Test 1 parameters are re-fitted by
bounded nonlinear least squares (scipy least_squares, 'trf') in log coordinates within the
locked search bounds, with a complex-step Jacobian. Two observation configurations:
  A: residuals (G(t_i) - G_obs,i) / G_ref
  B: A plus 6 rows W * (x_s(1799) - x*_s(1799)) / x_ref,s with W = 1000 (terminal state imposed
     approximately as in the SBINN's hard constraint)
Two starts per grid point: the truth and the SBINN estimate of run B after extension.
The reported objective is the glucose RMSE [mg] at the observation times (no noise model, so no
confidence intervals). Writes results/validation/identifiability/profiles/.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

OUT = ROOT / "results" / "validation" / "identifiability" / "profiles"
GRIDS = {"C2": [28.8, 35.0, 50.0, 72.0, 100.0, 144.0, 200.0, 259.2],
         "tp": [4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0]}
W_TERMINAL = 1000.0
RTOL = 1e-9


def setup():
    from run_experiment import make_data
    from sbinn_ultradian.model import NOMINAL
    from sbinn_ultradian.sbinn import TEST1_PARAMS
    t, sim, idx, g = make_data(360, 0.0, 0)
    t_obs = t[idx]
    G_ref = float(np.sqrt(np.mean(sim.x[:, 2] ** 2)))
    x_ref = np.sqrt(np.mean(sim.x ** 2, axis=0))
    return dict(names=list(TEST1_PARAMS), t_obs=t_obs, g_obs=g, G_ref=G_ref, x_ref=x_ref,
                x_end=sim.x[-1], nominal={n: NOMINAL[n] for n in TEST1_PARAMS})


def fit(job):
    from sbinn_ultradian.sbinn import param_range
    from sbinn_ultradian.sensitivity import sensitivities, solve
    S = setup()
    prof, value, cfg, start_label, start = job
    free = [n for n in S["names"] if n != prof]
    lo = np.log([param_range(n)[0] for n in free])
    hi = np.log([param_range(n)[1] for n in free])
    t_eval = np.union1d(S["t_obs"], [1799.0])
    io = np.searchsorted(t_eval, S["t_obs"])
    ie = int(np.searchsorted(t_eval, 1799.0))

    def theta(phi):
        th = dict(zip(free, np.exp(phi)))
        th[prof] = value
        return th

    def resid(phi):
        x = solve(theta(phi), t_eval, rtol=RTOL)
        r = (x[io, 2] - S["g_obs"]) / S["G_ref"]
        if cfg == "B":
            r = np.r_[r, W_TERMINAL * (x[ie] - S["x_end"]) / S["x_ref"]]
        return r

    def jac(phi):
        _, Sx = sensitivities(theta(phi), free, t_eval, rtol=RTOL)
        J = Sx[io, 2, :] / S["G_ref"]
        if cfg == "B":
            J = np.vstack([J, W_TERMINAL * Sx[ie] / S["x_ref"][:, None]])
        return J

    phi0 = np.clip(np.log([start[n] for n in free]), lo + 1e-9, hi - 1e-9)
    a = time.time()
    sol = least_squares(resid, phi0, jac=jac, bounds=(lo, hi), method="trf", x_scale="jac",
                        ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=60)
    x = solve(theta(sol.x), t_eval, rtol=1e-11)
    g_rmse = float(np.sqrt(np.mean((x[io, 2] - S["g_obs"]) ** 2)))
    term = float(np.max(np.abs(x[ie] - S["x_end"]) / S["x_ref"]))
    th = theta(sol.x)
    at_bound = [n for n, p in zip(free, sol.x) if min(p - lo[free.index(n)], hi[free.index(n)] - p) < 1e-3]
    return {"profile": prof, "value": value, "config": cfg, "start": start_label,
            "G_rmse_mg": g_rmse, "terminal_max_rel_mismatch": term, "nfev": int(sol.nfev),
            "status": int(sol.status), "wall_s": time.time() - a, "params": th,
            "free_at_bound": at_bound}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--quick", action="store_true", help="one job, for timing")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    S = setup()
    from sbinn_ultradian import checkpoint as ck
    from sbinn_ultradian.sbinn import TEST1_PARAMS, BoundedParams
    src = ROOT / "runs" / "m4B_ext800k" / "checkpoints" / ck.FINAL
    if not src.exists():
        src = ROOT / "runs" / "m4B_ext700k" / "checkpoints" / ck.FINAL
    bp = BoundedParams(TEST1_PARAMS)
    bp.load_state_dict(ck.load(src)["params"])
    starts = {"truth": S["nominal"], "sbinn_B": bp.snapshot()}
    jobs = [(p, v, c, sl, st) for p, grid in GRIDS.items() for v in grid for c in ("A", "B")
            for sl, st in starts.items()]
    if args.quick:
        jobs = [("C2", 35.0, "A", "truth", starts["truth"])]
    a = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        results = list(ex.map(fit, jobs))
    # reference: model at the true parameters (global optimum of the noise-free problem)
    from sbinn_ultradian.sensitivity import solve
    t_eval = np.union1d(S["t_obs"], [1799.0])
    x = solve(S["nominal"], t_eval, rtol=1e-11)
    io = np.searchsorted(t_eval, S["t_obs"])
    truth_rmse = float(np.sqrt(np.mean((x[io, 2] - S["g_obs"]) ** 2)))
    sbinn_eval = {}
    for name in ("m3B_t1_random_s0", "m4B_ext700k", "m4B_ext800k"):
        p = ROOT / "runs" / name / "checkpoints" / ck.FINAL
        if p.exists():
            b = BoundedParams(TEST1_PARAMS)
            b.load_state_dict(ck.load(p)["params"])
            xb = solve(b.snapshot(), t_eval, rtol=1e-11)
            sbinn_eval[name] = float(np.sqrt(np.mean((xb[io, 2] - S["g_obs"]) ** 2)))
    out = {"grids": GRIDS, "W_terminal": W_TERMINAL, "rtol_fit": RTOL, "start_sbinn_from": str(src),
           "truth_G_rmse_mg": truth_rmse, "sbinn_params_resimulated_G_rmse_mg": sbinn_eval,
           "results": results, "wall_s": time.time() - a, "workers": args.workers}
    (OUT / ("profile_quick.json" if args.quick else "profiles.json")).write_text(json.dumps(out, indent=1))
    if not args.quick:
        with open(OUT / "profiles.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["profile", "value", "config", "start", "G_rmse_mg", "terminal_max_rel_mismatch",
                        "nfev", "status", "free_at_bound"] + S["names"])
            for r in results:
                w.writerow([r[k] for k in ("profile", "value", "config", "start", "G_rmse_mg",
                                           "terminal_max_rel_mismatch", "nfev", "status")]
                           + [";".join(r["free_at_bound"])] + [r["params"][n] for n in S["names"]])
    for r in results:
        print(r["profile"], r["value"], r["config"], r["start"], "G_rmse=%.4g mg" % r["G_rmse_mg"],
              "term=%.2e" % r["terminal_max_rel_mismatch"], "nfev", r["nfev"], "%.0fs" % r["wall_s"],
              r["free_at_bound"])
    print("truth G rmse", truth_rmse, "sbinn resim", sbinn_eval, "wall", out["wall_s"])


if __name__ == "__main__":
    main()
