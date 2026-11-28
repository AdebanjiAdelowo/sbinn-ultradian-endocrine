"""Complex-step sensitivities vs finite differences (short horizon, CPU, deterministic)."""
import numpy as np

from sbinn_ultradian.model import NOMINAL, simulate
from sbinn_ultradian.sensitivity import fd_sensitivity, sensitivities, solve

T = np.linspace(0.0, 700.0, 141)
TRUE = {n: NOMINAL[n] for n in ("tp", "C2", "k", "beta", "Ub")}


def test_real_solution_matches_reference_simulator():
    assert np.allclose(solve({}, T), simulate(T).x, rtol=1e-8, atol=1e-6)


# C2's sensitivities are about 100x smaller than the others (f2 is saturated), so solver
# round-off in the finite-difference reference is relatively larger and varies by platform:
# 2.1e-6 on macOS arm64, 1.04e-5 on ubuntu-latest x86_64.
TOL = {"C2": 5e-5}


def test_complex_step_matches_central_differences():
    _, S = sensitivities(TRUE, list(TRUE), T)
    for j, n in enumerate(TRUE):
        fd = fd_sensitivity(TRUE, n, T)
        scale = np.abs(fd).max(0) + 1e-12
        assert np.all(np.abs(S[:, :, j] - fd).max(0) / scale < TOL.get(n, 1e-5)), n


def test_initial_condition_has_zero_sensitivity():
    _, S = sensitivities(TRUE, list(TRUE), T)
    assert np.all(S[0] == 0.0)
