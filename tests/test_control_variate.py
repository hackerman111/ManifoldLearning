"""Unit and mathematical-property tests for orthogonal mixture control-variate ADP."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from ADP.core.ADP_Config import ADP_Config
from ADP.core.ADP_Solver import ADP_solver
from ADP.core.control_variate import ControlVariateConfig
from ADP.core.multi.ADP_multi_index import ADP_multi_index
from ADP.engine.common.control_variate import (
    calculate_control_variate_statistics,
    fit_cross_fitted_mixture,
)
from ADP.engine.common.statistic import calculate_statistics
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance
from ADP.solver.grassman import solve as solve_grassman


def _brute_force_cv_I(
    X: np.ndarray,
    Y: np.ndarray,
    g_hat: np.ndarray,
    basis: np.ndarray,
    W: np.ndarray,
    Phi: np.ndarray,
    *,
    normalized: bool,
    local_ridge: float,
    eta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Direct definition of I_j^{cv} via explicit Y_tilde_{ij} = Y_i - eta R_{2,j}^perp(i)."""
    J, P, _ = Phi.shape
    m = basis.shape[1]
    Xc = X - X.mean(axis=0)
    Z = Xc @ basis
    I_out = np.empty((J, P), dtype=float)
    S_out = np.empty(J, dtype=float)
    for j in range(J):
        w = W[j]
        mass_j = float(np.sum(w))
        a = w / mass_j
        mu_j = a @ Xc
        z_bar_j = a @ Z
        g_bar_j = float(a @ g_hat)
        dZ = Z - z_bar_j
        dg = g_hat - g_bar_j
        G_j = dZ.T @ (a[:, None] * dZ)
        tau = local_ridge * max(float(np.trace(G_j)) / m, 1e-12)
        c_g = np.linalg.solve(G_j + tau * np.eye(m), dZ.T @ (a * dg))
        r2_perp = dg - dZ @ c_g
        y_tilde = Y - eta * r2_perp
        y_tilde_bar = float(a @ y_tilde)
        S_out[j] = y_tilde_bar

        Q = Phi[j] @ (Xc - mu_j).T
        Q = Q - (Q @ a)[:, None]
        Q = Q * a
        summed = Q.sum(axis=1)
        iy = Q @ y_tilde - summed * y_tilde_bar
        if not normalized:
            iy *= mass_j
        I_out[j] = iy
    return I_out, S_out


@pytest.mark.parametrize("normalized", [False, True])
@pytest.mark.parametrize("sparse_mode", [False, True])
@pytest.mark.parametrize("m", [1, 3])
def test_proposition1_exact_moment_identity_and_mean_preservation(
    normalized: bool, sparse_mode: bool, m: int
) -> None:
    """Verify I_j^{cv} = I_j(Y) - eta*(I_j(g) - U_j Y_k c_{j,g}) to machine precision."""
    rng = np.random.default_rng(123 + m + int(normalized) * 10 + int(sparse_mode) * 100)
    n, d, J, P = 120, 8, 15, 6
    X = rng.standard_normal((n, d))
    basis, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
    Z = X @ basis
    Y = np.sin(Z[:, 0]) + 0.5 * (Z[:, -1] ** 2) + 0.2 * rng.standard_normal(n)
    g_hat = 0.8 * np.sin(Z[:, 0]) + 0.4 * (Z[:, -1] ** 2) + 0.1 * Z[:, 0]

    # Build weights with mixed sparsity.
    W = np.exp(-0.5 * np.sum((X[None, :, :] - X[:J, None, :]) ** 2, axis=2) / 4.0)
    if sparse_mode:
        # Keep top-25 neighbors per center so sparse/local branch is triggered.
        mask = np.zeros_like(W, dtype=bool)
        top_idx = np.argpartition(W, -25, axis=1)[:, -25:]
        mask[np.arange(J)[:, None], top_idx] = True
        W = np.where(mask, W, 0.0)

    Phi = rng.standard_normal((J, P, d))
    Phi /= np.linalg.norm(Phi, axis=2, keepdims=True)
    eta = 0.73
    local_ridge = 1e-6

    W_in = csr_matrix(W) if sparse_mode else W
    stats_cv, diag = calculate_control_variate_statistics(
        X,
        Y,
        g_hat,
        basis,
        W_in,
        Phi,
        batch_size=4,
        normalized=normalized,
        local_ridge=local_ridge,
        eta_mode="fixed",
        eta=eta,
    )
    I_ref, S_ref = _brute_force_cv_I(
        X,
        Y,
        g_hat,
        basis,
        W,
        Phi,
        normalized=normalized,
        local_ridge=local_ridge,
        eta=eta,
    )
    stats_std = calculate_statistics(
        X, Y, W_in, Phi, batch_size=4, normalized=normalized
    )

    assert np.allclose(stats_cv.I, I_ref, rtol=1e-11, atol=1e-12)
    assert np.allclose(stats_cv.S, S_ref, rtol=1e-12, atol=1e-12)
    assert np.allclose(stats_cv.S, stats_std.S, rtol=1e-12, atol=1e-12)
    assert np.allclose(stats_cv.U, stats_std.U, rtol=1e-12, atol=1e-12)
    assert diag.eta_used == pytest.approx(eta)


def test_zero_eta_matches_standard_statistics_exactly() -> None:
    """When eta=0, calculate_control_variate_statistics equals calculate_statistics."""
    rng = np.random.default_rng(7)
    n, d, J, P, m = 80, 6, 10, 5, 2
    X = rng.standard_normal((n, d))
    basis, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
    Y = (X @ basis[:, 0]) ** 2 + rng.standard_normal(n) * 0.1
    g_hat = rng.standard_normal(n)
    W = np.exp(-0.25 * np.sum((X[None, :, :] - X[:J, None, :]) ** 2, axis=2))
    Phi = rng.standard_normal((J, P, d))
    Phi /= np.linalg.norm(Phi, axis=2, keepdims=True)

    stats_std = calculate_statistics(X, Y, W, Phi, normalized=True)
    stats_cv, diag = calculate_control_variate_statistics(
        X,
        Y,
        g_hat,
        basis,
        W,
        Phi,
        normalized=True,
        eta_mode="fixed",
        eta=0.0,
    )
    assert np.allclose(stats_cv.I, stats_std.I, rtol=1e-12, atol=1e-13)
    assert np.allclose(stats_cv.U, stats_std.U, rtol=1e-12, atol=1e-13)
    assert np.allclose(stats_cv.mass, stats_std.mass, rtol=1e-12, atol=1e-13)
    assert np.allclose(stats_cv.S, stats_std.S, rtol=1e-12, atol=1e-13)
    assert diag.var_ratio == pytest.approx(1.0)


def test_linear_link_auto_shutoff_leaves_statistics_unchanged() -> None:
    """On a purely linear link R_2 == 0, orthogonal residual vanishes."""
    rng = np.random.default_rng(19)
    n, d, J, P, m = 200, 6, 12, 5, 2
    X = rng.standard_normal((n, d))
    basis, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
    Y = 1.5 * (X @ basis[:, 0]) - 0.7 * (X @ basis[:, 1])
    W = np.exp(-0.2 * np.sum((X[None, :, :] - X[:J, None, :]) ** 2, axis=2))
    Phi = rng.standard_normal((J, P, d))
    Phi /= np.linalg.norm(Phi, axis=2, keepdims=True)

    cfg = ControlVariateConfig(n_centers=20, n_folds=5)
    g_hat, oof_r2 = fit_cross_fitted_mixture(X @ basis, Y, cfg, seed=19)
    assert oof_r2 > 0.999

    stats_std = calculate_statistics(X, Y, W, Phi, normalized=True)
    stats_cv, _ = calculate_control_variate_statistics(
        X, Y, g_hat, basis, W, Phi, normalized=True, eta_mode="auto", eta=1.0
    )
    assert np.allclose(stats_cv.I, stats_std.I, rtol=1e-3, atol=1e-3)


def test_proposition2_zero_anchor_bias_under_gaussian_kernel() -> None:
    """Verify E_j[R_{2,j}^perp(Y_k^T X) (X - mu_j)] == 0 even when Y_k != Y_*."""
    rng = np.random.default_rng(2026)
    n, d, m = 60_000, 6, 2
    X = rng.standard_normal((n, d))
    # Deliberately tilted off-center point and arbitrary Y_k.
    Y_k, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
    x0 = np.array([0.8, -0.5, 0.3, -0.4, 0.2, 0.6])
    # Gaussian kernel weights -> exact Gaussian local weighted distribution!
    h = 1.8
    dist2 = np.sum((X - x0[None, :]) ** 2, axis=1)
    w = np.exp(-0.5 * dist2 / (h * h))
    a = w / np.sum(w)

    # Strongly nonlinear deterministic function of Z = X @ Y_k.
    Z = X @ Y_k
    g = Z[:, 0] ** 2 + np.sin(2.0 * Z[:, 1]) + 0.5 * Z[:, 0] * Z[:, 1]

    mu = a @ X
    z_bar = a @ Z
    g_bar = float(a @ g)
    dX = X - mu
    dZ = Z - z_bar
    dg = g - g_bar

    G = dZ.T @ (a[:, None] * dZ)
    c_g = np.linalg.solve(G, dZ.T @ (a * dg))
    r2_perp = dg - dZ @ c_g

    raw_moment = dX.T @ (a * dg)
    cv_moment = dX.T @ (a * r2_perp)

    # Raw moment is O(1); orthogonal control-variate moment must vanish (~O(1/sqrt(n_eff))).
    assert np.linalg.norm(raw_moment) > 0.3
    assert np.linalg.norm(cv_moment) < 0.03


def test_proposition3_variance_reduction_and_end_to_end_grassmann_fit() -> None:
    """Verify variance reduction on curved link and end-to-end ADP_Grassmann fit."""
    rng = np.random.default_rng(101)
    n, d, m = 400, 10, 2
    X = rng.standard_normal((n, d))
    B_true, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
    Z = X @ B_true
    Y = Z[:, 0] ** 2 + np.sin(2.0 * Z[:, 1]) + 0.1 * rng.standard_normal(n)

    common = dict(
        seed=42,
        N_loc=25,
        N_lin=d + 3 * 25,
        N_J=80,
        N_phi=10,
        lambda_penalty=0.05,
        center_displacement=0.0,
        a=2.0 ** (1.0 / m),
        h_min=0.4,
        select_step="best",
        estimator="new",
    )
    cfg_base = ADP_Config(**common)
    cfg_cv = ADP_Config(
        **common,
        control_variate=ControlVariateConfig(n_centers=30, n_folds=5),
    )

    m_base = ADP_multi_index(
        m, cfg_base, solver=ADP_solver(solve_grassman, max_steps=15, tol=1e-6)
    ).fit(X, Y)
    m_cv = ADP_multi_index(
        m, cfg_cv, solver=ADP_solver(solve_grassman, max_steps=15, tol=1e-6)
    ).fit(X, Y)

    # Identical initialization (RNG streams unaffected by control_variate).
    assert np.allclose(m_base.result_.beta_init, m_cv.result_.beta_init)
    # Control variate diagnostics recorded and achieve real variance reduction.
    cv_diags = [row["control_variate"] for row in m_cv.trace_]
    assert len(cv_diags) == len(m_cv.trace_)
    assert any(d_row["eta_used"] > 0.3 and d_row["var_ratio"] < 0.85 for d_row in cv_diags)
    # Accurate recovery of the true 2D subspace.
    assert subspace_distance(m_cv.basis_, B_true) < 0.1
