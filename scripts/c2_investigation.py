"""C2 investigation (Milestone 4, MILESTONE_4_IDENTIFIABILITY.md §C2).

    python scripts/c2_investigation.py
Writes results/validation/identifiability/c2/.

f2(G) = Ub (1 - exp(-u)), u = G / (C2 Vg)   (insulin-independent glucose utilisation, mg/min)
df2/dln C2 = -Ub u exp(-u)
1. saturation: u along the true trajectory for C2 = 144 and 35; f2/Ub and df2/dlnC2.
2. perturbation: all other parameters true, same x(0) and meals; C2 in a grid; difference of all
   six states from the C2 = 144 trajectory (rel L2, max abs) on [0, 1799] and the forecast window.
3. local sensitivity of each state to ln C2 at C2 = 144 and C2 = 35 (complex step).
Compensation by the other parameters is evaluated by the profile analysis (profile_analysis.py).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
from sbinn_ultradian.model import MEAL_Q_ALL, MEAL_T_ALL, NOMINAL, STATE_NAMES  # noqa: E402
from sbinn_ultradian.sensitivity import sensitivities, solve  # noqa: E402

OUT = ROOT / "results" / "validation" / "identifiability" / "c2"
GRID = [28.8, 35.0, 50.0, 72.0, 100.0, 144.0, 200.0, 259.2]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t = np.arange(0.0, 3000.0, 1.0)
    tr = t <= 1799
    kw = dict(meal_t=MEAL_T_ALL, meal_q=MEAL_Q_ALL)
    x_true = solve({}, t, rtol=1e-12, **kw)
    G, Vg, Ub = x_true[:, 2], NOMINAL["Vg"], NOMINAL["Ub"]
    res = {"saturation": {}}
    for c2 in (144.0, 35.0):
        u = G / (c2 * Vg)
        res["saturation"][str(c2)] = {
            "u_min": float(u[tr].min()), "u_max": float(u[tr].max()),
            "f2_over_Ub_min": float((1 - np.exp(-u[tr])).min()),
            "max_abs_df2_dlnC2_mg_per_min": float((Ub * u * np.exp(-u))[tr].max()),
            "max_f2_deficit_Ub_exp_minus_u_mg_per_min": float((Ub * np.exp(-u))[tr].max())}
    rows = []
    trajs = {}
    for c2 in GRID:
        x = solve({"C2": c2}, t, rtol=1e-12, **kw)
        trajs[c2] = x
        for win, sel in (("0-1799", tr), ("1799-3000", ~tr)):
            d = x[sel] - x_true[sel]
            for i, s in enumerate(STATE_NAMES):
                rows.append([c2, win, s, float(np.linalg.norm(d[:, i]) / np.linalg.norm(x_true[sel, i])),
                             float(np.abs(d[:, i]).max())])
    with open(OUT / "c2_perturbation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["C2", "window", "state", "rel_l2_vs_C2_144", "max_abs_diff"])
        w.writerows(rows)
    np.savez(OUT / "c2_trajectories.npz", t=t, **{f"C2_{c}": trajs[c] for c in GRID})
    res["local_sensitivity_rms_per_unit_lnC2"] = {}
    for c2 in (144.0, 35.0):
        x, S = sensitivities({"C2": c2}, ["C2"], t[tr], rtol=1e-12)
        res["local_sensitivity_rms_per_unit_lnC2"][str(c2)] = {
            s: {"abs_rms": float(np.sqrt(np.mean(S[:, i, 0] ** 2))),
                "rel_to_state_rms": float(np.sqrt(np.mean(S[:, i, 0] ** 2)) / np.sqrt(np.mean(x[:, i] ** 2)))}
            for i, s in enumerate(STATE_NAMES)}
    res["perturbation_summary_G_rel_l2_train"] = {r[0]: r[3] for r in rows if r[1] == "0-1799" and r[2] == "G"}
    res["perturbation_summary_max_state_rel_l2_train"] = {
        c2: max(r[3] for r in rows if r[0] == c2 and r[1] == "0-1799") for c2 in GRID}
    (OUT / "c2_report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
