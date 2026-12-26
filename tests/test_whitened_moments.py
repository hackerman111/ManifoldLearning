"""Tests for whitened directional moments, guarded AO, and Gaussian refinement."""

from __future__ import annotations

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.sparse import csr_matrix

from ADP import (
    ADP_Config,
    ADP_multi_index,
    ADP_solver,
    ControlVariateConfig,
    GaussianRefineConfig,
    TrajectoryGuard,
    WhitenedMomentsConfig,
    average_step,
    calculate_whitened_statistics,
    design_reference,
    gaussian_columns,
    gaussian_reference,
    refine_gaussian,
    safe_choice,
)
from ADP.engine.common.gaussian_refine import subspace_distance_fast
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance
from ADP.solver.ao import solve as solve_ao
from ADP.solver.grassman import solve as solve_grassman
from ADP.solver.LSMR import solve as solve_lsmr


def _random_basis(rng: np.random.Generator, d: int, m: int) -> np.ndarray:
    return np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")[0]


def _profile_loss(A: np.ndarray, u: np.ndarray, w: np.ndarray, Q: np.ndarray) -> float:
    total = 0.0
    for a, v, s in zip(A, u, w, strict=True):
        c = np.linalg.lstsq(a @ Q, v, rcond=1e-10)[0]
        total += float(s * np.linalg.norm(v - a @ Q @ c) ** 2)
    return total


def test_theorem1_whitened_covariance_metric_and_shift_invariance() -> None:
    """Verify Formula (1), Theorem 1 noise trace, e^T C^+ e, and shift invariance."""
    rng = np.random.default_rng(5151)
    n, d, m, q = 33, 8, 3, 5
    X = rng.standard_normal((n, d))
    y = rng.standard_normal(n)
    w = rng.uniform(0.1, 1.0, size=n)
    a = w / w.sum()
    phi = np.random.default_rng(33).standard_normal((q, d))
    phi /= np.linalg.norm(phi, axis=-1, keepdims=True)

    L = phi @ ((X - a @ X).T * a)
    V = np.linalg.svd(L, full_matrices=False)[2]

    stats, y_bar, diag = calculate_whitened_statistics(
        X, y, w[None, :], phi[None, :, :], index_dim=m, scale="unit"
    )
    assert stats is not None
    assert diag.active_windows == 1
    assert diag.min_rank == q
    assert_allclose(y_bar[0], a @ y, atol=1e-13)

    # Check Formula (1) up to SVD sign flips (row-wise alignment with V).
    A_ref = V @ X
    u_ref = V @ y
    # Compare inner products / projections (sign-invariant across SVD rows).
    assert_allclose(
        (stats.U[0] * np.sqrt(stats.mass[0])).T @ (stats.U[0] * np.sqrt(stats.mass[0])),
        A_ref.T @ A_ref,
        atol=1e-11,
    )
    assert_allclose(
        (stats.U[0] * np.sqrt(stats.mass[0])).T @ (stats.I[0] * np.sqrt(stats.mass[0])),
        A_ref.T @ u_ref,
        atol=1e-11,
    )

    for _ in range(10):
        Q = _random_basis(rng, d, m)
        T = V @ X @ Q
        R = np.eye(q) - T @ np.linalg.pinv(T)
        # Theorem 1: isotropic noise contribution is exactly q - m for every Q.
        assert np.linalg.norm(R @ V) ** 2 == pytest.approx(q - m, abs=1e-10)
        e = L @ (y - X @ Q @ rng.standard_normal(m))
        assert float(e @ np.linalg.pinv(L @ L.T) @ e) == pytest.approx(
            float(np.linalg.norm(np.linalg.pinv(L) @ e) ** 2), abs=1e-10
        )
        assert _profile_loss(stats.U, stats.I, stats.mass, Q) == pytest.approx(
            float(np.linalg.norm(R @ V @ y) ** 2), abs=1e-11
        )

    # Shift invariance (X + const, y + const) -> identical whitened profile.
    X_shift = X + 1e3 * rng.standard_normal(d)
    y_shift = y + 1e3
    stats_shift, _, _ = calculate_whitened_statistics(
        X_shift, y_shift, w[None, :], phi[None, :, :], index_dim=m, scale="unit"
    )
    assert stats_shift is not None
    Q = _random_basis(rng, d, m)
    assert _profile_loss(
        stats_shift.U, stats_shift.I, stats_shift.mass, Q
    ) == pytest.approx(
        _profile_loss(stats.U, stats.I, stats.mass, Q), rel=1e-10, abs=1e-10
    )


def test_full_row_space_skip_and_sparse_weight_equivalence() -> None:
    """When q >= d, directions=None matches full-rank Phi; CSR matches dense weights."""
    rng = np.random.default_rng(77)
    n, d, m, J = 45, 6, 2, 8
    X = rng.standard_normal((n, d))
    y = rng.standard_normal(n)
    W = np.exp(-0.5 * np.sum((X[None, :, :] - X[:J, None, :]) ** 2, axis=2) / 3.0)
    # Sparsify to top 15 neighbors per center.
    mask = np.zeros_like(W, dtype=bool)
    top = np.argpartition(W, -15, axis=1)[:, -15:]
    mask[np.arange(J)[:, None], top] = True
    W = np.where(mask, W, 0.0)

    Phi = rng.standard_normal((J, d + 2, d))
    Phi /= np.linalg.norm(Phi, axis=-1, keepdims=True)

    s_phi, yb_phi, d_phi = calculate_whitened_statistics(
        X, y, W, Phi, index_dim=m, scale="unit"
    )
    s_none, yb_none, d_none = calculate_whitened_statistics(
        X, y, W, None, index_dim=m, n_centers=J, scale="unit"
    )
    s_csr, yb_csr, d_csr = calculate_whitened_statistics(
        X, y, csr_matrix(W), None, index_dim=m, n_centers=J, scale="unit"
    )
    assert s_phi is not None and s_none is not None and s_csr is not None
    assert d_none.full_row_space is True
    assert d_phi.active_windows == d_none.active_windows == d_csr.active_windows == J
    assert_allclose(yb_phi, yb_none, atol=1e-13)
    assert_allclose(yb_none, yb_csr, atol=1e-13)

    Q = _random_basis(rng, d, m)
    loss_phi = _profile_loss(s_phi.U, s_phi.I, s_phi.mass, Q)
    loss_none = _profile_loss(s_none.U, s_none.I, s_none.mass, Q)
    loss_csr = _profile_loss(s_csr.U, s_csr.I, s_csr.mass, Q)
    assert loss_none == pytest.approx(loss_phi, rel=1e-10, abs=1e-10)
    assert loss_csr == pytest.approx(loss_none, rel=1e-12, abs=1e-12)


def test_whitened_drops_low_rank_windows_cleanly() -> None:
    """Drop windows with < m+2 neighbors or rank <= m; all-dropped returns None."""
    rng = np.random.default_rng(101)
    n, d, m = 20, 6, 3
    X = rng.standard_normal((n, d))
    y = rng.standard_normal(n)
    W = np.zeros((2, n))
    # Only 3 nonzero weights < m + 2 = 5 -> must drop both windows.
    W[0, :3] = 1.0
    W[1, 3:6] = 1.0
    stats, y_bar, diag = calculate_whitened_statistics(
        X, y, W, None, index_dim=m, n_centers=2, scale="unit"
    )
    assert stats is None
    assert diag.active_windows == 0
    assert diag.dropped_windows == 2
    assert y_bar.shape == (2,)


def test_ao_normal_equations_descent_and_guard() -> None:
    """Verify exact AO normal equations, Formula (5) descent, and Theorem 5 guard."""
    rng = np.random.default_rng(5151)
    m, d, J, q, lam = 3, 9, 20, 6, 0.05
    A = rng.standard_normal((J, q, d))
    u = rng.standard_normal((J, q))
    w = rng.uniform(0.1, 5.0, size=J)
    Q = _random_basis(rng, d, m)

    c = [np.linalg.lstsq(a @ Q, v, rcond=None)[0] for a, v in zip(A, u, strict=True)]
    G = np.vstack(
        [np.kron(t[None, :], np.sqrt(s) * a) for t, s, a in zip(c, w, A, strict=True)]
    )
    rhs = (np.sqrt(w)[:, None] * u).ravel()
    B = (
        np.linalg.lstsq(
            np.vstack([G, np.sqrt(lam) * np.eye(m * d)]),
            np.r_[rhs, np.sqrt(lam) * Q.T.ravel()],
            rcond=None,
        )[0]
        .reshape(m, d)
        .T
    )

    res = solve_ao(Q.T, A, u, mass=w, lambda_prox=lam, max_steps=1)
    Q1 = res.index.T
    assert subspace_distance_fast(Q1, np.linalg.qr(B, mode="reduced")[0]) < 1e-11
    assert (
        _profile_loss(A, u, w, Q1) + lam * float(np.linalg.norm(B - Q) ** 2)
        <= _profile_loss(A, u, w, Q) + 1e-11
    )

    # Small guard radius forces Formula (14) step damping while keeping strict descent.
    r = 1e-3
    assert subspace_distance_fast(Q1, Q) > r
    res_guarded = solve_ao(
        Q.T, A, u, mass=w, lambda_prox=lam, max_steps=1, guard=TrajectoryGuard(Q, r)
    )
    Q2 = res_guarded.index.T
    assert 0.0 < subspace_distance_fast(Q2, Q) <= r
    assert _profile_loss(A, u, w, Q2) < _profile_loss(A, u, w, Q)
    assert res_guarded.diagnostics["guard_damped_steps"] == 1


def test_guard_after_adaptive_windows_end_to_end() -> None:
    """Theorem 5: outer steps stay within guard radius; r=0 and r=1 boundary cases."""
    rng = np.random.default_rng(2026)
    n, d, m = 250, 6, 2
    X = rng.standard_normal((n, d))
    y = X[:, 0] * X[:, 1] + 0.3 * rng.standard_normal(n)
    ref = _random_basis(rng, d, m)
    r = 0.04

    common = {
        "seed": 11,
        "N_loc": 10,
        "N_phi": 5,
        "h_min": 0.5,
        "select_step": "last",
    }
    m_guarded = ADP_multi_index(
        m,
        ADP_Config(
            **common,
            whitened_moments=WhitenedMomentsConfig(guard=TrajectoryGuard(ref, r)),
        ),
    ).fit(X, y)
    assert len(m_guarded.trace_) >= 2
    for row in m_guarded.trace_:
        assert subspace_distance(row["basis"], ref) <= r + 1e-11
    assert_allclose(m_guarded.basis_.T @ m_guarded.basis_, np.eye(m), atol=1e-12)

    m_zero = ADP_multi_index(
        m,
        ADP_Config(
            **common,
            whitened_moments=WhitenedMomentsConfig(guard=TrajectoryGuard(ref, 0.0)),
        ),
    ).fit(X, y)
    assert_allclose(m_zero.basis_, ref, atol=1e-14)
    assert m_zero.result_.stop_reason == "guard_zero_radius"

    m_one = ADP_multi_index(
        m,
        ADP_Config(
            **common,
            whitened_moments=WhitenedMomentsConfig(guard=TrajectoryGuard(ref, 1.0)),
        ),
    ).fit(X, y)
    m_plain = ADP_multi_index(
        m,
        ADP_Config(**common, whitened_moments=WhitenedMomentsConfig()),
    ).fit(X, y)
    assert subspace_distance(m_one.basis_, m_plain.basis_) < 1e-12


@pytest.mark.parametrize("solver_kind", ["ao", "grassman", "lsmr"])
def test_whitened_moments_interoperates_with_all_solvers(solver_kind: str) -> None:
    """WhitenedMomentsConfig works cleanly with AO, Grassmann, and LSMR solvers."""
    rng = np.random.default_rng(314)
    n, d, m = 450, 10, 2
    X = rng.standard_normal((n, d))
    B = _random_basis(rng, d, m)
    z = X @ B
    f = z[:, 0] ** 2 + 0.8 * z[:, 1] ** 2 + 0.5 * z[:, 0] * z[:, 1]
    y = (f - f.mean()) / f.std() + 0.15 * rng.standard_normal(n)

    cfg = ADP_Config(
        seed=7,
        N_loc=10,
        N_phi=10,
        h_min=1.0,
        select_step="last",
        whitened_moments=WhitenedMomentsConfig(),
    )
    if solver_kind == "ao":
        solver = ADP_solver(solve_ao, max_steps=5)
    elif solver_kind == "grassman":
        solver = ADP_solver(solve_grassman, max_steps=15, tol=1e-6)
    else:
        solver = ADP_solver(solve_lsmr, max_steps=5, tol=1e-6)

    model = ADP_multi_index(m, cfg, solver=solver).fit(X, y)
    assert subspace_distance(model.basis_, B) < 0.12
    assert all("whitened_moments" in row for row in model.trace_)


def test_gaussian_refine_invariance_and_weak_axis_recovery() -> None:
    """Verify basis/affine invariance and Section 11 lost-axis recovery."""
    rng = np.random.default_rng(5151)
    X = rng.standard_normal((640, 8))
    B = _random_basis(rng, 8, 3)
    z = X @ B
    y = z[:, 0] * z[:, 1] + np.sin(z[:, 2]) + 0.2 * rng.standard_normal(len(X))
    Q = _random_basis(rng, 8, 3)
    S = _random_basis(rng, 3, 3)

    U = refine_gaussian(X, y, Q, seed=777, rtol=0.0)
    T = refine_gaussian(X, 2.0 * y + 7.0, Q @ S, seed=777, rtol=0.0)
    assert subspace_distance_fast(U, T) < 1e-9
    assert_allclose(U.T @ U, np.eye(3), atol=1e-12)

    # Section 11: additive function with a completely missing 3rd axis in pilot Q.
    rng2 = np.random.default_rng(20001)
    n, d, m = 4000, 20, 3
    X2 = rng2.standard_normal((n, d))
    B2 = _random_basis(rng2, d, m)
    z2 = X2 @ B2
    f2 = np.sin(z2[:, 0]) + 0.5 * z2[:, 1] ** 2 + 0.35 * np.tanh(z2[:, 2])
    y2 = (f2 - f2.mean()) / f2.std() + 0.3 * rng2.standard_normal(n)

    # Pilot with w = (a, 0, b), e_2, and a pure noise direction orthogonal to B2.
    a_coef = np.exp(-0.5)
    b_coef = 0.21
    w_vec = (a_coef * B2[:, 0] + b_coef * B2[:, 2]) / np.hypot(a_coef, b_coef)
    noise_dir = rng2.standard_normal(d)
    noise_dir -= B2 @ (B2.T @ noise_dir)
    noise_dir /= np.linalg.norm(noise_dir)
    Q_lost = np.column_stack([w_vec, B2[:, 1], noise_dir])
    assert np.linalg.norm(B2 - Q_lost @ (Q_lost.T @ B2), ord=2) > 0.99

    Q_rec = refine_gaussian(X2, y2, Q_lost, seed=999)
    assert subspace_distance(Q_rec, B2) < 0.10
    assert np.linalg.norm(B2 - Q_rec @ (Q_rec.T @ B2), ord=2) < 0.20

    # End-to-end integration via ADP_Config.whitened_moments.gaussian_refine.
    cfg = ADP_Config(
        seed=42,
        N_loc=10,
        N_J=200,
        N_phi=10,
        h_min=1.0,
        select_step="last",
        whitened_moments=WhitenedMomentsConfig(
            gaussian_refine=GaussianRefineConfig(seed=999)
        ),
    )
    model = ADP_multi_index(m, cfg).fit(X2[:1200], y2[:1200])
    assert "pre_refine_basis" in model.effective_parameters_
    assert "gaussian_refine" in model.effective_parameters_
    assert model.basis_.shape == (d, m)


def test_references_and_safe_choice() -> None:
    """Verify design_reference, gaussian_reference, and Theorem 4 safe_choice."""
    rng = np.random.default_rng(5151)
    X = rng.standard_normal((140, 5))
    B = _random_basis(rng, 5, 1)
    R, r = design_reference(
        X, (X @ B).ravel() + 7.0, 1, lipschitz=0.0, sigma=0.0, mass=20.0
    )
    assert subspace_distance_fast(R, B) < 1e-11
    assert r == 0.0

    base = _random_basis(rng, 5, 1)
    selected, gain = safe_choice(base, [], R, 1.0)
    assert gain == 0.0
    assert_allclose(selected, base)

    for _ in range(20):
        ref = np.linalg.qr(B + 0.04 * rng.standard_normal(B.shape), mode="reduced")[0]
        rad = subspace_distance_fast(ref, B) + 0.001
        selected, gain = safe_choice(base, [_random_basis(rng, 5, 1)], ref, rad)
        assert (
            subspace_distance_fast(selected, B) ** 2 + gain
            <= subspace_distance_fast(base, B) ** 2 + 1e-12
        )
        assert subspace_distance_fast(selected, B) <= 3.0 * rad + 1e-12

    Qg, rg = gaussian_reference(X, (X @ B).ravel(), 1, risk=0.05, seed=123)
    assert Qg.shape == (5, 1)
    assert_allclose(Qg.T @ Qg, np.eye(1), atol=1e-12)
    assert 0.0 < rg <= 1.0
    S_cols, centers = gaussian_columns(X, (X @ B).ravel(), 1, seed=123)
    assert S_cols.shape == (5, 1)
    assert centers.shape == (1, 5)
    Q_step = average_step(X, (X @ B).ravel(), base, degree=3, order=1, extra=S_cols)
    assert_allclose(Q_step.T @ Q_step, np.eye(1), atol=1e-12)


def test_config_validation_errors() -> None:
    """Verify strict boundary validation on new config classes and combinations."""
    ref = np.eye(5, 2)
    with pytest.raises(ValueError, match="scale"):
        WhitenedMomentsConfig(scale="invalid")
    with pytest.raises(ValueError, match=r"spectrum_beta=0\.0"):
        WhitenedMomentsConfig(spectrum_beta=2.0, guard=TrajectoryGuard(ref, 0.2))
    with pytest.raises(ValueError, match="orthonormal"):
        TrajectoryGuard(np.ones((5, 2)), 0.2)
    with pytest.raises(ValueError, match="estimator='new'"):
        ADP_Config(estimator="legacy", whitened_moments=WhitenedMomentsConfig())
    with pytest.raises(ValueError, match="control_variate"):
        ADP_Config(
            control_variate=ControlVariateConfig(),
            whitened_moments=WhitenedMomentsConfig(),
        )
    with pytest.raises(ValueError, match=r"ADP\.solver\.ao\.solve"):
        X = np.random.default_rng(0).standard_normal((80, 5))
        y = X[:, 0] + X[:, 1]
        ADP_multi_index(
            2,
            ADP_Config(
                whitened_moments=WhitenedMomentsConfig(guard=TrajectoryGuard(ref, 0.2))
            ),
            solver=ADP_solver(solve_grassman),
        ).fit(X, y)
