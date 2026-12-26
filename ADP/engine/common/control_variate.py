"""Orthogonal mixture control-variate debiasing for ADP_Grassmann statistics.

Implements the exact moment identity from
``docs/notes/adp-grassmann-control-variate.md``:

    I_j^{cv} = I_j(Y) - eta * (I_j(g_hat) - U_j Y_k c_{j,g})

where ``g_hat`` is a cross-fitted low-dimensional polynomial + Gaussian RBF
mixture on ``Z = X Y_k`` and ``c_{j,g}`` is its local WLS slope in window ``j``.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.sparse import csr_matrix

from ...core.ADP_Statistic import ADP_Statistics
from ...core.control_variate import ControlVariateConfig
from . import utils
from .statistic import _normalized_residual


@dataclass(frozen=True, slots=True)
class ControlVariateDiagnostics:
    """Per-step diagnostics for orthogonal mixture control-variate debiasing."""

    eta_used: float
    var_ratio: float
    oof_r2: float
    cov_num: float
    var_v: float
    var_r_lin: float


def _build_features(
    Z_std: np.ndarray,
    centers: np.ndarray,
    bandwidth: float,
    degree_poly: int,
) -> np.ndarray:
    """Build [1, linear, optional quadratic, Gaussian RBF] design matrix."""
    n, m = Z_std.shape
    blocks: list[np.ndarray] = [np.ones((n, 1), dtype=float), Z_std]
    if degree_poly == 2:
        quad_cols = [
            Z_std[:, a] * Z_std[:, b] for a in range(m) for b in range(a, m)
        ]
        blocks.append(np.column_stack(quad_cols))
    if len(centers) > 0:
        # Squared Euclidean distances (n, R).
        diff = Z_std[:, None, :] - centers[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        rbf = np.exp(-0.5 * dist2 / (bandwidth * bandwidth))
        blocks.append(rbf)
    return np.hstack(blocks)


def _select_rbf_centers(
    Z_train: np.ndarray,
    n_centers: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, float]:
    """Select deterministic RBF centers and median pairwise distance scale."""
    n_train = Z_train.shape[0]
    k = min(n_centers, max(0, n_train // 2))
    if k == 0:
        return np.empty((0, Z_train.shape[1]), dtype=float), 1.0
    idx = rng.choice(n_train, size=k, replace=False)
    centers = Z_train[idx].copy()
    if k >= 2:
        diff = centers[:, None, :] - centers[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        tri = d2[np.triu_indices(k, k=1)]
        med = float(np.sqrt(np.median(tri))) if len(tri) > 0 else 1.0
    else:
        med = 1.0
    if not np.isfinite(med) or med < 0.25:
        med = 1.0
    return centers, med


def _fit_ridge_gcv(
    Phi: np.ndarray,
    y: np.ndarray,
    ridge_grid: tuple[float, ...],
) -> np.ndarray:
    """Fit ridge regression with unpenalized intercept and GCV selection."""
    n, D = Phi.shape
    gram = Phi.T @ Phi
    rhs = Phi.T @ y
    penalty = np.eye(D, dtype=float)
    penalty[0, 0] = 0.0  # Do not penalize intercept.

    best_gcv = float("inf")
    best_coef: np.ndarray | None = None
    for lam in ridge_grid:
        A = gram + (lam * n) * penalty
        try:
            coef = np.linalg.solve(A, rhs)
            hat_mat = np.linalg.solve(A, gram)
        except np.linalg.LinAlgError:
            coef = np.linalg.lstsq(A, rhs, rcond=None)[0]
            hat_mat = np.linalg.lstsq(A, gram, rcond=None)[0]
        resid = y - Phi @ coef
        mse = float(np.mean(resid * resid))
        df = float(np.trace(hat_mat))
        denom = max(1.0 - df / n, 1e-3)
        gcv = mse / (denom * denom)
        if np.isfinite(gcv) and gcv < best_gcv:
            best_gcv = gcv
            best_coef = coef

    if best_coef is None:
        best_coef = np.zeros(D, dtype=float)
        best_coef[0] = float(np.mean(y))
    return best_coef


def fit_cross_fitted_mixture(
    Z: np.ndarray,
    Y: np.ndarray,
    cfg: ControlVariateConfig,
    *,
    seed: int = 0,
) -> tuple[np.ndarray, float]:
    """Fit a K-fold cross-fitted polynomial+RBF mixture on ``Z = X Y_k``.

    Returns ``(g_hat, oof_r2)`` where ``g_hat`` has shape ``(n,)`` and is
    strictly out-of-fold when ``cfg.n_folds >= 2``.
    """
    Z = np.asarray(Z, dtype=float)
    if Z.ndim == 1:
        Z = Z[:, None]
    Y = np.asarray(Y, dtype=float).ravel()
    n = len(Y)
    if Z.shape[0] != n:
        raise ValueError("Z and Y must have the same number of rows")

    rng = np.random.default_rng(seed)
    n_folds = min(cfg.n_folds, n)
    if n_folds <= 1:
        mu = np.mean(Z, axis=0)
        scale = np.maximum(np.std(Z, axis=0), 1e-8)
        Z_std = (Z - mu) / scale
        centers, med = _select_rbf_centers(Z_std, cfg.n_centers, rng)
        bw = max(cfg.bandwidth_scale * med, 0.25)
        Phi = _build_features(Z_std, centers, bw, cfg.degree_poly)
        coef = _fit_ridge_gcv(Phi, Y, cfg.ridge_grid)
        g_hat = Phi @ coef
    else:
        perm = rng.permutation(n)
        folds = np.array_split(perm, n_folds)
        g_hat = np.empty(n, dtype=float)
        for fold_idx in range(n_folds):
            val_idx = folds[fold_idx]
            tr_idx = np.concatenate(
                [folds[b] for b in range(n_folds) if b != fold_idx]
            )
            Z_tr = Z[tr_idx]
            Y_tr = Y[tr_idx]
            Z_val = Z[val_idx]

            mu = np.mean(Z_tr, axis=0)
            scale = np.maximum(np.std(Z_tr, axis=0), 1e-8)
            Z_tr_std = (Z_tr - mu) / scale
            Z_val_std = (Z_val - mu) / scale

            centers, med = _select_rbf_centers(Z_tr_std, cfg.n_centers, rng)
            bw = max(cfg.bandwidth_scale * med, 0.25)
            Phi_tr = _build_features(Z_tr_std, centers, bw, cfg.degree_poly)
            Phi_val = _build_features(Z_val_std, centers, bw, cfg.degree_poly)
            coef = _fit_ridge_gcv(Phi_tr, Y_tr, cfg.ridge_grid)
            g_hat[val_idx] = Phi_val @ coef

    y_var = float(np.var(Y))
    mse = float(np.mean((Y - g_hat) ** 2))
    oof_r2 = 1.0 - mse / y_var if y_var > 1e-15 else 0.0
    return g_hat, oof_r2


def _solve_2rhs(G: np.ndarray, rhs: np.ndarray, local_ridge: float) -> np.ndarray:
    """Solve ``(G + tau I_m) C = rhs`` stably for ``G (m, m)`` and ``rhs (m, 2)``."""
    m = G.shape[0]
    scale = max(float(np.trace(G)) / m, 1e-12)
    tau = local_ridge * scale
    if tau > 0.0:
        A = G + tau * np.eye(m, dtype=float)
        try:
            return np.linalg.solve(A, rhs)
        except np.linalg.LinAlgError:
            pass
    return np.linalg.lstsq(G, rhs, rcond=None)[0]


def calculate_control_variate_statistics(
    X: np.ndarray,
    Y: np.ndarray,
    g_hat: np.ndarray,
    basis: np.ndarray,
    weights: np.ndarray | csr_matrix | Iterator[tuple[int, np.ndarray]],
    directions: np.ndarray,
    batch_size: int = 32,
    *,
    normalized: bool = False,
    local_ridge: float = 1e-6,
    eta_mode: str = "auto",
    eta: float = 1.0,
    oof_r2: float = 0.0,
) -> tuple[ADP_Statistics, ControlVariateDiagnostics]:
    """Compute exact control-variate debiased ADP statistics in a single pass.

    Parameters
    ----------
    X : (n, d) covariate array.
    Y : (n,) response array.
    g_hat : (n,) surrogate mixture predictions ``f_hat_k(Y_k^T X)``.
    basis : (d, m) orthonormal basis ``Y_k`` (or ``(d,)`` for ``m=1``).
    weights : dense ``(J, n)``, CSR ``(J, n)``, or block iterator of weights.
    directions : ``(J, P, d)`` unit sketch directions.
    """
    utils._check_batch_size(batch_size)
    utils.require(isinstance(normalized, bool), "normalized must be boolean", TypeError)
    X, Y, Phi = utils._prepare_data(X, Y, directions)
    g_hat = np.asarray(g_hat, dtype=float).ravel()
    if g_hat.shape != Y.shape or not np.all(np.isfinite(g_hat)):
        raise ValueError("g_hat must be a finite 1D array matching Y")
    Y_k = np.asarray(basis, dtype=float)
    if Y_k.ndim == 1:
        Y_k = Y_k[:, None]
    if Y_k.ndim != 2 or Y_k.shape[0] != X.shape[1]:
        raise ValueError("basis must have shape (d,) or (d, m)")
    m = Y_k.shape[1]

    J, P, d = Phi.shape
    x_bar = X.mean(axis=0)
    Xc = X - x_bar
    Z = Xc @ Y_k  # (n, m)

    I_y = np.empty((J, P), dtype=float)
    I_g = np.empty((J, P), dtype=float)
    U = np.empty((J, P, d), dtype=float)
    c_g = np.empty((J, m), dtype=float)
    mass = np.empty(J, dtype=float)
    mean = np.empty((J, d), dtype=float)
    n_eff = np.empty(J, dtype=float)
    eta_diag = np.empty((J, P), dtype=float)
    S = np.empty(J, dtype=float)

    total_num = 0.0
    total_den = 0.0
    total_res_y2 = 0.0

    sparse = isinstance(weights, csr_matrix)
    if isinstance(weights, csr_matrix):
        sparse_weights = csr_matrix(weights, copy=True)
        if sparse_weights.shape != (J, len(X)):
            raise ValueError("sparse weights must have shape (J, n)")
        sparse_weights.sum_duplicates()
        sparse_weights.eliminate_zeros()
        blocks = (
            (s, sparse_weights[s : s + batch_size]) for s in range(0, J, batch_size)
        )
    else:
        blocks = utils._weight_blocks(weights, J, X.shape[0], batch_size)

    expected_start = 0
    for start, W in blocks:
        utils._check_weight_block_order(start, expected_start, J)
        if isinstance(W, csr_matrix):
            if np.any(~np.isfinite(W.data)) or np.any(W.data < 0):
                raise ValueError("weights must be finite and nonnegative")
            mass_block = np.asarray(W.sum(axis=1)).ravel()
            if np.any(mass_block <= 0):
                raise ValueError("local mass must be positive")
        else:
            W, mass_block = utils._prepare_weight_block(W, X.shape[0])

        stop = start + cast(tuple[int, int], W.shape)[0]
        batch = slice(start, stop)
        Phib = Phi[batch]
        B = stop - start

        use_local = sparse or 4 * int(np.count_nonzero(W, axis=1).max()) <= X.shape[0]
        if use_local:
            for local_j in range(B):
                if isinstance(W, csr_matrix):
                    section = slice(W.indptr[local_j], W.indptr[local_j + 1])
                    indices = W.indices[section]
                    a_vec = W.data[section] / mass_block[local_j]
                else:
                    indices = np.flatnonzero(W[local_j])
                    a_vec = W[local_j, indices] / mass_block[local_j]

                loc_X = Xc[indices]
                loc_Y = Y[indices]
                loc_g = g_hat[indices]
                loc_Z = Z[indices]

                mu_j = a_vec @ loc_X
                y_bar_j = float(a_vec @ loc_Y)
                g_bar_j = float(a_vec @ loc_g)
                z_bar_j = a_vec @ loc_Z

                # Standard ADP moments for Y, g_hat, and X using identical Q.
                Q = Phib[local_j] @ (loc_X - mu_j).T
                residual = Q @ a_vec
                denom = np.abs(Q) @ a_vec
                eta_row = np.divide(
                    np.abs(residual),
                    denom,
                    out=np.zeros_like(residual),
                    where=denom != 0,
                )
                Q -= residual[:, None]
                Q *= a_vec
                summed = Q.sum(axis=1)

                iy_j = Q @ loc_Y - summed * y_bar_j
                ig_j = Q @ loc_g - summed * g_bar_j
                u_j = Q @ loc_X - summed[:, None] * mu_j
                if not normalized:
                    iy_j *= mass_block[local_j]
                    ig_j *= mass_block[local_j]
                    u_j *= mass_block[local_j]

                idx_j = start + local_j
                I_y[idx_j] = iy_j
                I_g[idx_j] = ig_j
                U[idx_j] = u_j
                mean[idx_j] = mu_j + x_bar
                n_eff[idx_j] = 1.0 / float(a_vec @ a_vec)
                eta_diag[idx_j] = eta_row
                S[idx_j] = y_bar_j
                mass[idx_j] = mass_block[local_j]

                # Local WLS slopes of g_hat and Y on Z = Xc Y_k.
                dZ = loc_Z - z_bar_j
                dg = loc_g - g_bar_j
                dy = loc_Y - y_bar_j
                w_dZ = a_vec[:, None] * dZ
                G_j = dZ.T @ w_dZ
                rhs_j = np.column_stack((w_dZ.T @ dg, w_dZ.T @ dy))
                slopes = _solve_2rhs(G_j, rhs_j, local_ridge)
                cg_j = slopes[:, 0]
                cy_j = slopes[:, 1]
                c_g[idx_j] = cg_j

                v_j = dg - dZ @ cg_j
                r_lin_j = dy - dZ @ cy_j
                w_orig = mass_block[local_j] * a_vec
                total_num += float(np.sum(w_orig * r_lin_j * v_j))
                total_den += float(np.sum(w_orig * v_j * v_j))
                total_res_y2 += float(np.sum(w_orig * r_lin_j * r_lin_j))
        else:
            A = W / mass_block[:, None]
            mu_blk = A @ Xc
            y_bar_blk = A @ Y
            g_bar_blk = A @ g_hat
            z_bar_blk = A @ Z

            Q = (Phib.reshape(-1, d) @ Xc.T).reshape(B, P, len(Xc))
            Q -= Phib @ mu_blk[..., None]
            residual = (Q @ A[..., None]).squeeze(-1)
            eta_blk = _normalized_residual(A, Q, residual)
            Q -= residual[..., None]
            Q *= A[:, None, :]
            summed = Q.sum(axis=2)

            iy_blk = Q @ Y - summed * y_bar_blk[:, None]
            ig_blk = Q @ g_hat - summed * g_bar_blk[:, None]
            u_blk = (Q.reshape(-1, len(Xc)) @ Xc).reshape(B, P, d)
            u_blk -= summed[..., None] * mu_blk[:, None, :]
            if not normalized:
                iy_blk *= mass_block[:, None]
                ig_blk *= mass_block[:, None]
                u_blk *= mass_block[:, None, None]

            I_y[batch] = iy_blk
            I_g[batch] = ig_blk
            U[batch] = u_blk
            mean[batch] = mu_blk + x_bar
            n_eff[batch] = 1.0 / np.square(A).sum(axis=1)
            eta_diag[batch] = eta_blk
            S[batch] = y_bar_blk
            mass[batch] = mass_block

            dZ = Z[None, :, :] - z_bar_blk[:, None, :]  # (B, n, m)
            dg = g_hat[None, :] - g_bar_blk[:, None]  # (B, n)
            dy = Y[None, :] - y_bar_blk[:, None]  # (B, n)
            G_blk = np.einsum("bi,bim,bik->bmk", A, dZ, dZ)
            rg_blk = np.einsum("bi,bim,bi->bm", A, dZ, dg)
            ry_blk = np.einsum("bi,bim,bi->bm", A, dZ, dy)

            cg_blk = np.empty((B, m), dtype=float)
            cy_blk = np.empty((B, m), dtype=float)
            for local_j in range(B):
                rhs_j = np.column_stack((rg_blk[local_j], ry_blk[local_j]))
                slopes = _solve_2rhs(G_blk[local_j], rhs_j, local_ridge)
                cg_blk[local_j] = slopes[:, 0]
                cy_blk[local_j] = slopes[:, 1]
            c_g[batch] = cg_blk

            v_blk = dg - np.einsum("bim,bm->bi", dZ, cg_blk)
            r_lin_blk = dy - np.einsum("bim,bm->bi", dZ, cy_blk)
            w_orig = mass_block[:, None] * A
            total_num += float(np.sum(w_orig * r_lin_blk * v_blk))
            total_den += float(np.sum(w_orig * v_blk * v_blk))
            total_res_y2 += float(np.sum(w_orig * r_lin_blk * r_lin_blk))

        expected_start = stop

    utils.require(expected_start == J, "weight blocks do not cover all directions")

    if eta_mode == "fixed":
        eta_used = float(eta)
    else:
        if total_den > 1e-15:
            eta_used = float(np.clip(total_num / (total_den + 1e-12), 0.0, eta))
        else:
            eta_used = 0.0

    # Proposition 1: I_j^{cv} = I_j(Y) - eta * (I_j(g_hat) - U_j Y_k c_{j,g}).
    proj_g = np.einsum("jpd,dm,jm->jp", U, Y_k, c_g)
    I_cv = I_y - eta_used * (I_g - proj_g)

    after_var = total_res_y2 - 2.0 * eta_used * total_num + (eta_used**2) * total_den
    var_ratio = max(0.0, after_var) / (total_res_y2 + 1e-12) if total_res_y2 > 0 else 1.0

    stats = ADP_Statistics(
        I=I_cv,
        U=U,
        mass=mass,
        mean=mean,
        n_eff=n_eff,
        eta=eta_diag,
        S=S,
    )
    diag = ControlVariateDiagnostics(
        eta_used=eta_used,
        var_ratio=var_ratio,
        oof_r2=float(oof_r2),
        cov_num=total_num,
        var_v=total_den,
        var_r_lin=total_res_y2,
    )
    return stats, diag
