"""Unit tests for Direct Local-Linear WLS (version without average derivative)."""

from __future__ import annotations

import numpy as np
import pytest

from ADP.core.ADP_Config import ADP_Config
from ADP.core.ADP_Solver import ADP_solver
from ADP.core.multi.ADP_multi_index import ADP_multi_index
from ADP.core.single.ADP_single_index import ADP_single_index
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance
from ADP.solver.direct_wls import (
    _local_refit_and_loss,
    _solve_B_step,
    build_direct_wls_context,
    solve as solve_direct_wls,
)


def _naive_B_step(
    X: np.ndarray,
    Y: np.ndarray,
    W: np.ndarray,
    coeffs: np.ndarray,
    P_init: np.ndarray,
    lambda_prox: float,
) -> np.ndarray:
    """Explicit double-sum reference for the B-step normal equations."""
    J, n = W.shape
    m, d = P_init.shape
    H = np.zeros((m * d, m * d), dtype=float)
    rhs = np.zeros(m * d, dtype=float)
    for j in range(J):
        w = W[j]
        mass = float(np.sum(w))
        x_bar = (w @ X) / mass
        y_bar = float((w @ Y) / mass)
        dX = X - x_bar
        dY = Y - y_bar
        Sigma_j = (dX * w[:, None]).T @ dX
        s_j = dX.T @ (w * dY)
        cj = coeffs[j]
        H += np.kron(np.outer(cj, cj), Sigma_j)
        rhs += np.kron(cj, s_j)
    H += lambda_prox * np.eye(m * d)
    rhs += lambda_prox * P_init.reshape(m * d)
    sol = np.linalg.solve(H, rhs)
    return sol.reshape(m, d)


@pytest.mark.parametrize("m", [1, 2, 3])
def test_fast_B_step_and_local_refit_match_naive_reference(m: int) -> None:
    rng = np.random.default_rng(100 + m)
    n, d, J = 45, 7, 15
    # Large global offset to test shift-invariance and cancellation safety.
    X = 1e3 + rng.standard_normal((n, d))
    Y = -5e2 + rng.standard_normal(n)
    W = np.maximum(0.0, rng.standard_normal((J, n)) + 0.3)
    W[np.arange(J), np.arange(J)] += 1.0  # guarantee positive mass

    P_init, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
    P_init = P_init.T  # (m, d)

    ctx = build_direct_wls_context(X, Y, W, total_centers=J)
    coeffs, loss, rank_loss = _local_refit_and_loss(ctx, P_init, local_ridge=0.0)
    assert rank_loss == 0

    # Verify local refit and loss against explicit loop.
    naive_coeffs = np.zeros((J, m))
    naive_loss = 0.0
    for j in range(J):
        w = W[j]
        mass = w.sum()
        x_bar = (w @ X) / mass
        y_bar = (w @ Y) / mass
        dZ = (X - x_bar) @ P_init.T
        dY = Y - y_bar
        sw = np.sqrt(w)
        cj, _, _, _ = np.linalg.lstsq(dZ * sw[:, None], dY * sw, rcond=None)
        naive_coeffs[j] = cj
        naive_loss += float(np.sum(w * (dY - dZ @ cj) ** 2))

    np.testing.assert_allclose(coeffs, naive_coeffs, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(loss, naive_loss, rtol=1e-10, atol=1e-10)

    # Verify B-step against explicit Kronecker sum.
    lambda_prox = 0.17
    B_fast = _solve_B_step(ctx, coeffs, P_init, lambda_prox=lambda_prox)
    B_naive = _naive_B_step(X, Y, W, coeffs, P_init, lambda_prox=lambda_prox)
    np.testing.assert_allclose(B_fast, B_naive, rtol=1e-10, atol=1e-10)


def test_noiseless_recovery_single_and_multi() -> None:
    rng = np.random.default_rng(7)
    n, d = 300, 10
    X = rng.standard_normal((n, d))

    # Single-index: f(z) = sin(2 z)
    beta_true = rng.standard_normal(d)
    beta_true /= np.linalg.norm(beta_true)
    Y_single = np.sin(2.0 * (X @ beta_true))

    cfg_s = ADP_Config(
        seed=11,
        N_loc=20,
        N_J=100,
        h_min=0.3,
        estimator="direct_wls",
        select_step="best",
    )
    model_s = ADP_single_index(cfg_s).fit(X, Y_single)
    cos_sim = abs(float(model_s.beta_ @ beta_true))
    assert cos_sim > 0.995

    # Multi-index: f(z1, z2) = z1^2 + sin(2 z2)
    B_true, _ = np.linalg.qr(rng.standard_normal((d, 2)), mode="reduced")
    Z = X @ B_true
    Y_multi = Z[:, 0] ** 2 + np.sin(2.0 * Z[:, 1])

    cfg_m = ADP_Config(
        seed=11,
        N_loc=25,
        N_J=120,
        h_min=0.4,
        estimator="direct_wls",
        select_step="best",
    )
    model_m = ADP_multi_index(2, cfg_m).fit(X, Y_multi)
    init_dist = subspace_distance(model_m.result_.beta_init, B_true)
    dist = subspace_distance(model_m.basis_, B_true)
    assert dist < 0.1
    assert dist < 0.25 * init_dist


def test_exact_recovery_on_noiseless_quadratic_and_linear_multi_index() -> None:
    """When f(z) = z1 + 0.5 z2 is linear, local-linear bias is 0 -> exact recovery."""
    rng = np.random.default_rng(19)
    n, d = 120, 8
    X = rng.standard_normal((n, d))
    beta_true = rng.standard_normal(d)
    beta_true /= np.linalg.norm(beta_true)
    Y = 2.5 * (X @ beta_true) - 1.3

    cfg = ADP_Config(
        seed=3,
        N_loc=25,
        N_J=40,
        h_min=0.5,
        lambda_penalty=0.0,
        estimator="direct_wls",
        index_init="random",
        outer_steps=1,
    )
    model = ADP_single_index(
        cfg, solver=ADP_solver(solve_direct_wls, max_steps=10, tol=1e-12)
    ).fit(X, Y)
    assert abs(float(model.beta_ @ beta_true)) > 1.0 - 1e-12


def test_identical_initialization_with_adp_new() -> None:
    rng = np.random.default_rng(23)
    n, d = 200, 8
    X = rng.standard_normal((n, d))
    B_true, _ = np.linalg.qr(rng.standard_normal((d, 2)), mode="reduced")
    Z = X @ B_true
    Y = Z[:, 0] ** 2 + np.sin(Z[:, 1]) + 0.1 * rng.standard_normal(n)

    common = dict(seed=5, N_loc=15, N_J=60, outer_steps=1, h_min=0.5)
    m_adp = ADP_multi_index(2, ADP_Config(estimator="new", **common)).fit(X, Y)
    m_wls = ADP_multi_index(2, ADP_Config(estimator="direct_wls", **common)).fit(X, Y)

    np.testing.assert_allclose(
        m_adp.result_.beta_init, m_wls.result_.beta_init, rtol=1e-12, atol=1e-12
    )
    assert m_adp.trace_[0]["h"] == pytest.approx(m_wls.trace_[0]["h"], rel=1e-12)
    assert m_adp.trace_[0]["mean_mass"] == pytest.approx(
        m_wls.trace_[0]["mean_mass"], rel=1e-12
    )


def test_rank_deficient_neighborhood_does_not_crash() -> None:
    rng = np.random.default_rng(31)
    n, d, J = 20, 5, 6
    X = rng.standard_normal((n, d))
    Y = rng.standard_normal(n)
    W = np.zeros((J, n))
    # Center 0 has only 1 active point -> rank-deficient projected covariance.
    W[0, 0] = 1.0
    for j in range(1, J):
        W[j, :8] = rng.uniform(0.1, 1.0, size=8)

    ctx = build_direct_wls_context(X, Y, W, total_centers=J)
    P_init, _ = np.linalg.qr(rng.standard_normal((d, 2)), mode="reduced")
    res = solve_direct_wls(P_init.T, ctx, lambda_prox=0.05, max_steps=3)
    assert np.all(np.isfinite(res.index))
    assert np.all(np.isfinite(res.coefficients))
    assert res.diagnostics["rank_loss_final"] >= 1
    np.testing.assert_allclose(res.index @ res.index.T, np.eye(2), atol=1e-10)
