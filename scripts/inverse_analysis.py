"""Preliminary interpretation of the finished inverse runs (not an identifiability analysis).

1. Late drift: relative change of every parameter over the last 100k stage-2 iterations.
2. C2 saturation: how much the true trajectory changes if only C2 is replaced by the value the
   runs converged to (other parameters at truth), and the size of f2's dependence on C2.
3. Different parameter sets, similar glucose: G misfit of whole-trajectory re-simulations.
4. Paper comparison: relative errors of the paper's Table 5 values vs this study.

    PYTHONPATH=src .venv/bin/python scripts/inverse_analysis.py
Writes results/validation/inverse/analysis.json and late_drift.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sbinn_ultradian import checkpoint as ck  # noqa: E402
from sbinn_ultradian.evaluation import dense_grid, solve_reference  # noqa: E402
from sbinn_ultradian.model import NOMINAL  # noqa: E402

OUT = ROOT / "results" / "validation" / "inverse"
RUNS = {"A": "m3A_t1_center", "B": "m3B_t1_random_s0", "C": "m3C_t1_random_s1",
        "D": "m3D_t2_random_s0"}


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def main():
    res, rows = {"late_drift": {}}, []
    finals = {}
    for k, name in RUNS.items():
        pl = ck.load(ROOT / "runs" / name / "checkpoints" / ck.FINAL)
        h = pl["history"]
        st, it = np.array(h["stage"]), np.array(h["it"])
        i500 = int(np.where((st == 2) & (it == 500000))[0][0])
        i600 = int(np.where((st == 2) & (it == 600000))[0][0])
        p5, p6 = h["params"][i500], h["params"][i600]
        finals[k] = p6
        d = {n: (p6[n] - p5[n]) / NOMINAL[n] for n in p6}
        res["late_drift"][k] = {"max_abs_change_per_100k_rel_to_truth": max(abs(v) for v in d.values()),
                                "largest": sorted(d, key=lambda n: -abs(d[n]))[:5],
                                "toward_truth": {n: bool(abs(p6[n] - NOMINAL[n]) < abs(p5[n] - NOMINAL[n]))
                                                 for n in p6}}
        for n in p6:
            rows.append([k, n, p5[n], p6[n], d[n], abs(p6[n] - NOMINAL[n]) < abs(p5[n] - NOMINAL[n])])
    with open(OUT / "late_drift.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["exp", "parameter", "value_it500k", "value_it600k", "change_rel_to_truth",
                    "moved_toward_truth"])
        w.writerows(rows)

    # C2 saturation
    t = dense_grid(0.1)
    x_true, _ = solve_reference(t)
    c2_conv = float(np.mean([finals[k]["C2"] for k in finals]))
    x_c2, _ = solve_reference(t, params={"C2": c2_conv})
    G, Vg, Ub = x_true[:, 2], NOMINAL["Vg"], NOMINAL["Ub"]
    f2_true = Ub * (1 - np.exp(-G / (NOMINAL["C2"] * Vg)))
    f2_conv = Ub * (1 - np.exp(-G / (c2_conv * Vg)))
    res["C2_saturation"] = {
        "C2_true": NOMINAL["C2"], "C2_converged_mean_ABCD": c2_conv,
        "C2_converged_values": {k: finals[k]["C2"] for k in finals},
        "G_over_C2Vg_min_at_truth": float((G / (NOMINAL["C2"] * Vg)).min()),
        "f2_max_abs_change_mg_per_min": float(np.abs(f2_conv - f2_true).max()),
        "f2_change_relative_to_Ub": float(np.abs(f2_conv - f2_true).max() / Ub),
        "trajectory_rel_l2_change_if_only_C2_replaced": {s: rel(x_c2[:, i], x_true[:, i])
                                                         for i, s in enumerate(("Ip", "Ii", "G", "h1", "h2", "h3"))},
    }

    # Paper comparison
    paper_t1 = {"E": 0.209, "tp": 6.58, "ti": 96.6, "td": 11.8, "k": 0.00837, "Rm": 232, "a1": 6.56,
                "C1": 321, "C2": 52.6, "C4": 67.1, "C5": 25.2, "Ub": 68.3, "U0": 4.64, "Um": 79.0,
                "Rg": 182, "alpha": 7.89, "beta": 1.91}
    pe = {n: abs(v - NOMINAL[n]) / NOMINAL[n] for n, v in paper_t1.items()}
    k_true = 1 / 120
    pe["k_vs_0.0083"] = abs(0.00837 - 0.0083) / 0.0083
    pe["k"] = abs(0.00837 - k_true) / k_true
    res["paper_test1_rel_err"] = {"median": float(np.median([pe[n] for n in paper_t1])),
                                  "max": float(max(pe[n] for n in paper_t1)), "per_param": pe}
    res["this_study_test1_median_rel_err"] = {
        k: float(np.median([abs(finals[k][n] - NOMINAL[n]) / NOMINAL[n] for n in paper_t1]))
        for k in ("A", "B", "C")}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1)[:3500])


if __name__ == "__main__":
    main()
