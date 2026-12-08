"""Structural invariant tests for CohCut.

These run in a few seconds on a laptop at a small system size and verify
the gradient, gauge, light-cone and compression identities independently
of the paper's precomputed tables.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))
from cohcut import (  # noqa: E402
    Brickwork, build_channel_suite, teacher_background,
)
from cohcut import kernel as ck  # noqa: E402
from cohcut import train as ct   # noqa: E402

N, L, R = 6, 3, 1
MODEL = Brickwork(N, L, R)
BETA = teacher_background(42, L, N)
SUITE = build_channel_suite(N)
THETAS = ck.draw_thetas(6, L, N, 0.05, 1)
INPUTS = ck.sector_inputs(MODEL, 3, 202)
A_REL, GATES = ck.relative_phase_basis(MODEL)
G_NULL, _ = ck.gauge_null_basis(MODEL)
GAUGE_PRESERVING = ("amp_damp", "dephase", "depol", "inhom_dephase",
                    "site_amp_damp", "coh_diss_mix", "corr_dephase")


def _k_rel(channel=None, gamma=0.0):
    K, _ = ck.haar_kernel(MODEL, BETA, THETAS, channel, gamma)
    return K, A_REL.T @ K @ A_REL


def test_adjoint_channels():
    for name, ch in SUITE.items():
        assert ck.check_adjoint(ch, N) < 1e-12, name


def test_adjoint_gradient_matches_parameter_shift():
    theta = THETAS[0]
    for ch, gam in ((None, 0.0), (SUITE["dephase"], 0.05),
                    (SUITE["amp_damp"], 0.05), (SUITE["x_err"], 0.05)):
        g = ck.all_gradients(MODEL, INPUTS[0], theta, BETA, ch, gam)
        s = ck.parameter_shift_all(MODEL, INPUTS[0], theta, BETA, ch, gam)
        assert np.abs(g - s).max() < 1e-10


def test_gauge_counting():
    P = L * N
    assert A_REL.shape == (P, len(GATES))
    assert G_NULL.shape[1] == P - len(GATES) == L * N // 2
    # the relative phases and the gauge directions together span every phase
    assert np.linalg.matrix_rank(np.hstack([A_REL, G_NULL])) == P
    K, _ = _k_rel()
    assert np.abs(K @ G_NULL).max() < 1e-12 * np.abs(K).max() + 1e-15


def test_gauge_fix_preserves_the_function():
    rng = np.random.default_rng(5)
    theta = rng.uniform(-0.5, 0.5, size=(L, N))
    fixed = ck.gauge_fix(MODEL, theta)
    for x in INPUTS:
        a = ck.output_from(MODEL, x, theta, BETA)
        b = ck.output_from(MODEL, x, fixed, BETA)
        assert abs(a - b) < 1e-12


def test_gauge_leakage_vanishes_for_z_covariant_channels():
    for name in GAUGE_PRESERVING:
        K, _ = _k_rel(SUITE[name], 0.03)
        assert ck.gauge_leakage(K, G_NULL) < 1e-12, name


def test_gauge_leakage_is_nonzero_for_the_x_error_probe():
    K, _ = _k_rel(SUITE["x_err"], 0.03)
    assert ck.gauge_leakage(K, G_NULL) > 1e-9


def test_dead_coordinates_are_exactly_free_gates():
    _, Kr = _k_rel()
    cap = np.diag(Kr)
    dead = [g for g, c in zip(GATES, cap) if c <= 1e-10 * cap.max()]
    live = [g for g, c in zip(GATES, cap) if c > 1e-10 * cap.max()]
    assert dead and live
    for edge in dead:
        assert ck.gate_exactly_free(MODEL, BETA, edge, INPUTS, THETAS) < 1e-12
    assert ck.effective_dimension(Kr)["rank"] == len(live)


def test_amplitude_damping_law():
    err = ck.amp_damp_contraction_error(MODEL, INPUTS[0], THETAS[0], BETA,
                                        SUITE["amp_damp"], 0.05)
    assert err < 1e-12


def test_compression_bookkeeping():
    _, Kr = _k_rel()
    for rule in ("equal", "weighted"):
        res = ck.greedy_compress(Kr, 4, merge_rule=rule)
        U = res["U"]
        assert U.shape == (len(GATES), 4)
        assert np.abs(U.T @ U - np.eye(4)).max() < 1e-12
        assert abs(np.trace(U.T @ Kr @ U) - res["trace_kept"]) < 1e-12
        assert res["trace_kept"] <= res["trace0"] + 1e-15
    eq = ck.greedy_compress(Kr, 4, merge_rule="equal")
    wt = ck.greedy_compress(Kr, 4, merge_rule="weighted")
    assert wt["trace_kept"] >= eq["trace_kept"] - 1e-12


def test_projector_distance():
    _, Kr = _k_rel()
    U = ck.topk_direction_matrix(Kr, 4)
    assert ck.projector_distance(U, U) < 1e-12
    V = ck.random_direction_matrix(len(GATES), 4, 0)
    assert 0.0 <= ck.projector_distance(U, V) <= 1.0 + 1e-12


def test_full_student_reproduces_the_gauge_fixed_circuit():
    task = ct.make_task(MODEL, BETA, 4, 4, 500, 77, 0.5)
    student = ct.Student(MODEL, BETA, A_REL)
    theta0 = ck.draw_thetas(1, L, N, 0.05, 9)[0]
    phi = ct.initial_phi(student, theta0)
    for x in task["X_train"]:
        a = ck.output_from(MODEL, x, theta0, BETA)
        b = ck.output_from(MODEL, x, student.theta(phi), BETA)
        assert abs(a - b) < 1e-12


def test_population_risk_vanishes_at_the_teacher():
    task = ct.make_task(MODEL, BETA, 4, 4, 500, 77, 0.5)
    student = ct.Student(MODEL, BETA, A_REL)
    phi = ct.initial_phi(student, task["theta_star"])
    assert ct.population_risk(student, phi, task) < 1e-20
    assert ct.population_risk(student, phi, task, SUITE["dephase"], 0.02) > 1e-6
