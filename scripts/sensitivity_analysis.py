"""Local sensitivity / SVD analysis of glucose observations (Milestone 4, PARAMETER_SENSITIVITY.md).

    python scripts/sensitivity_analysis.py
Writes results/validation/identifiability/sensitivity/.

Coordinates: phi_j = ln(theta_j) for the 17 Test 1 parameters. Rows:
  config A ("G only"):      S_A[i, j] = dG(t_i)/dphi_j / G_ref, i over the 362 observation times
  config B ("G + x(1799)"): S_A plus 6 rows dx_s(1799)/dphi_j / x_ref,s (one row per state)
  config B_hard:            S_A restricted to the null space of the 6 terminal rows (the terminal
                            state imposed exactly, as the SBINN's hard constraint does)
x(0) rows are identically zero (the initial state does not depend on theta) and are reported,
not counted. G_ref = RMS of G over the training window; x_ref,s = RMS of state s.
All matrices are divided by sqrt(number of rows), so a singular value is the RMS relative change
of the observations per unit change of ln(theta) along the singular direction.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.linalg import null_space

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_experiment import make_data  # noqa: E402
from sbinn_ultradian import checkpoint as ck  # noqa: E402
from sbinn_ultradian.model import NOMINAL, STATE_NAMES  # noqa: E402
from sbinn_ultradian.sbinn import TEST1_PARAMS, BoundedParams  # noqa: E402
from sbinn_ultradian.sensitivity import fd_sensitivity, sensitivities  # noqa: E402

OUT = ROOT / "results" / "validation" / "identifiability" / "sensitivity"
NAMES = list(TEST1_PARAMS)
RANK_TOL = 1e-6          # relative to sigma_1; justified by the measured accuracy of S (§FD check)
DENSE = np.arange(0.0, 1800.0, 2.0)


def b_params(name):
    pl = ck.load(ROOT / "runs" / name / "checkpoints" / ck.FINAL)
    bp = BoundedParams(TEST1_PARAMS)
    bp.load_state_dict(pl["params"])
    return bp.snapshot(), pl["it"]


def analyse(theta, t_obs, label):
    t_all = np.union1d(t_obs, DENSE)
    x, S = sensitivities(theta, NAMES, t_all)
    io = np.searchsorted(t_all, t_obs)
    idn = np.searchsorted(t_all, DENSE)
    i_end = int(np.searchsorted(t_all, 1799.0))
    g_ref = np.sqrt(np.mean(x[idn, 2] ** 2))
    x_ref = np.sqrt(np.mean(x[idn] ** 2, axis=0))
    SA = S[io, 2, :] / g_ref
    T = S[i_end, :, :] / x_ref[:, None]                    # 6 x 17 terminal rows
    SB = np.vstack([SA, T])
    res = {"label": label, "theta": theta, "G_ref": float(g_ref), "x_ref": x_ref.tolist(),
           "x0_rows_max_abs": float(np.abs(S[0]).max())}
    for cfg, M in (("A_G_only", SA), ("B_G_plus_terminal_state", SB)):
        Mn = M / np.sqrt(M.shape[0])
        U, s, Vt = np.linalg.svd(Mn, full_matrices=False)
        res[cfg] = {"singular_values": s.tolist(), "condition_number": float(s[0] / s[-1]),
                    "numerical_rank": int((s > RANK_TOL * s[0]).sum()),
                    "rank_at_1e-3": int((s > 1e-3 * s[0]).sum()),
                    "rank_at_1e-2": int((s > 1e-2 * s[0]).sum()),
                    "weak_directions": [dict(zip(NAMES, map(float, Vt[-k]))) for k in (1, 2, 3)],
                    "column_norms": dict(zip(NAMES, map(float, np.linalg.norm(Mn, axis=0)))),
                    "column_cosine": (Mn.T @ Mn / np.outer(np.linalg.norm(Mn, axis=0),
                                                          np.linalg.norm(Mn, axis=0))).tolist()}
        F = Mn.T @ Mn
        C = np.linalg.pinv(F, rcond=1e-12)
        d = np.sqrt(np.abs(np.diag(C)))
        res[cfg]["fim_correlation"] = (C / np.outer(d, d)).tolist()
    # terminal state imposed exactly: G information left in the null space of T
    Tn = T / np.sqrt(T.shape[0])
    sT = np.linalg.svd(Tn, compute_uv=False)
    N = null_space(T)                                       # 17 x (17 - rank T)
    SAn = SA / np.sqrt(SA.shape[0])
    U, s, Vt = np.linalg.svd(SAn @ N, full_matrices=False)
    weak = [dict(zip(NAMES, map(float, N @ Vt[-k]))) for k in (1, 2, 3)]
    res["B_hard_terminal"] = {"terminal_rows_singular_values": sT.tolist(),
                              "terminal_rank": int((sT > RANK_TOL * sT[0]).sum()),
                              "null_space_dim": int(N.shape[1]),
                              "singular_values_G_in_null_space": s.tolist(),
                              "condition_number": float(s[0] / s[-1]),
                              "weak_directions": weak}
    res["time_resolved_G"] = {"t": DENSE.tolist(),
                              "dG_dlnTheta_over_Gref": (S[idn, 2, :] / g_ref).tolist()}
    res["latent_state_norms"] = {s_: dict(zip(NAMES, map(float, np.sqrt(np.mean(
        (S[idn, i, :] / x_ref[i]) ** 2, axis=0))))) for i, s_ in enumerate(STATE_NAMES)}
    return res, SA, SB


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    t, sim, idx, g = make_data(360, 0.0, 0)
    t_obs = t[idx]
    points = {"truth": {n: NOMINAL[n] for n in NAMES}}
    for name in ("m3B_t1_random_s0", "m4B_ext700k", "m4B_ext800k"):
        if (ROOT / "runs" / name / "checkpoints" / ck.FINAL).exists():
            th, it = b_params(name)
            points[f"B_{it // 1000}k"] = th
    report = {"rank_tolerance_rel": RANK_TOL, "n_obs": int(len(t_obs)), "points": {}}
    for label, th in points.items():
        r, SA, SB = analyse(th, t_obs, label)
        report["points"][label] = r
        np.save(OUT / f"S_A_{label}.npy", SA)
        np.save(OUT / f"S_B_{label}.npy", SB)
        print(label, "A cond %.3e rank %d (1e-3: %d)" % (r["A_G_only"]["condition_number"],
              r["A_G_only"]["numerical_rank"], r["A_G_only"]["rank_at_1e-3"]),
              "| B cond %.3e" % r["B_G_plus_terminal_state"]["condition_number"],
              "| hard: T rank %d, null dim %d, cond %.3e" % (r["B_hard_terminal"]["terminal_rank"],
              r["B_hard_terminal"]["null_space_dim"], r["B_hard_terminal"]["condition_number"]))

    # finite-difference validation at the truth for selected parameters (incl. C2, tp)
    fd_rows = []
    th = points["truth"]
    t_chk = np.union1d(t_obs, DENSE)
    _, S = sensitivities(th, NAMES, t_chk)
    for n in ("C2", "tp", "E", "k", "Ub", "beta", "ti"):
        j = NAMES.index(n)
        for h in (1e-3, 1e-4, 1e-5):
            fd = fd_sensitivity(th, n, t_chk, h=h)
            err = np.abs(S[:, :, j] - fd).max(0) / (np.abs(S[:, :, j]).max(0) + 1e-300)
            fd_rows.append([n, h] + [float(v) for v in err])
    with open(OUT / "fd_validation.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["parameter", "fd_step_ln"] + [f"max_rel_diff_{s}" for s in STATE_NAMES])
        w.writerows(fd_rows)
    report["fd_validation_max_rel_diff_G_at_h1e-4"] = {r[0]: r[2 + 2] for r in fd_rows if r[1] == 1e-4}

    # summary tables
    with open(OUT / "singular_values.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point", "config", "k", "singular_value", "relative_to_first"])
        for label, r in report["points"].items():
            for cfg, key in (("A_G_only", "singular_values"), ("B_G_plus_terminal_state", "singular_values"),
                             ("B_hard_terminal", "singular_values_G_in_null_space")):
                sv = r[cfg][key]
                for k, v in enumerate(sv, 1):
                    w.writerow([label, cfg, k, v, v / sv[0]])
    with open(OUT / "sensitivity_norms.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["point", "config", "parameter", "rms_rel_change_per_unit_lnTheta"])
        for label, r in report["points"].items():
            for cfg in ("A_G_only", "B_G_plus_terminal_state"):
                for n, v in r[cfg]["column_norms"].items():
                    w.writerow([label, cfg, n, v])
    (OUT / "sensitivity_report.json").write_text(json.dumps(report))
    print("FD validation (max rel diff in G, h=1e-4):", report["fd_validation_max_rel_diff_G_at_h1e-4"])


if __name__ == "__main__":
    main()
