"""Riemannian Grassmann solver for U-statistic & Split-Bilinear debiased ADP (Idea 1).

Preserves the exact multiindex.tex average-derivative representation (I_j, U_j, Phi_j),
replacing the rank-1 outer product I_j I_j^T in the profiled Grassmann objective
    J(Y) = -sum_j N_j tr(P_{U_j Y} S_j)
with a debiased symmetric matrix S_j:
  - "standard":     S_j = I_j I_j^T (exact match to ADP_Grassmann)
  - "hollow_kappa": S_j = I_j I_j^T - sum_i ((Y_i - S_j)^2 / kappa_{ji}) z_{ji} z_{ji}^T
                    where kappa_{ji} = 1 - 2 a_{ji} + sum_r a_{jr}^2
  - "hollow_raw":   S_j = I_j I_j^T - sum_i (Y_i - S_j)^2 z_{ji} z_{ji}^T
  - "split_k":      S_j = (1 / (K_j (K_j - 1))) sum_{b != b'} I_j^{(b)} (I_j^{(b')})^T
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse import csr_matrix

from ADP.core.ADP_Statistic import ADP_Statistics
from ADP.engine.common.statistic import calculate_statistics
from ADP.solver.LSMR import HPAOResult


@dataclass(slots=True)
class UStatPayload:
    """Side-channel payload attaching symmetric S_j matrices to ADP_Statistics."""

    S_mat: np.ndarray  # (J, p, p)
    mode: str
    clamped_kappa_frac: float = 0.0
    skipped_centers: int = 0


def build_ustat_statistics(
    X: np.ndarray,
    Y: np.ndarray,
    weights: np.ndarray | csr_matrix | Iterator[tuple[int, np.ndarray]],
    directions: np.ndarray,
    *,
    mode: str = "hollow_kappa",
    basis_prev: np.ndarray | None = None,
    n_folds: int = 2,
    fold_seed: int = 0,
    kappa_floor: float = 0.05,
    batch_size: int = 32,
    normalized: bool = True,
) -> tuple[ADP_Statistics, UStatPayload]:
    """Compute standard ADP_Statistics plus symmetric debiased S_j matrices."""
    X_arr = np.asarray(X, dtype=float)
    Y_arr = np.asarray(Y, dtype=float).ravel()
    Phi = np.asarray(directions, dtype=float)
    J, p, d = Phi.shape
    n = X_arr.shape[0]

    # Materialize iterator weights once (sparse if <=25% nonzero, else dense).
    if not isinstance(weights, (np.ndarray, csr_matrix)):
        W_full = np.empty((J, n), dtype=float)
        for start, block in weights:
            stop = start + block.shape[0]
            W_full[start:stop] = block
        weights = W_full

    stats = calculate_statistics(
        X_arr,
        Y_arr,
        weights,
        Phi,
        batch_size=batch_size,
        normalized=normalized,
    )

    if mode == "standard":
        S_mat = np.einsum("jp,jq->jpq", stats.I, stats.I)
        return stats, UStatPayload(S_mat=S_mat, mode=mode)

    S_mat = np.zeros((J, p, p), dtype=float)
    is_sparse = isinstance(weights, csr_matrix)
    W_dense = None if is_sparse else np.asarray(weights, dtype=float)

    if mode in {"hollow_kappa", "hollow_raw", "hollow_resid", "hollow_pool"}:
        clamped_count = 0
        total_active = 0
        B_prev = None if basis_prev is None else np.asarray(basis_prev, dtype=float)  # (d, m)
        for j in range(J):
            if is_sparse:
                row = weights.getrow(j)  # type: ignore[union-attr]
                idx = row.indices
                wj = row.data
            else:
                assert W_dense is not None
                wj_full = W_dense[j]
                idx = np.flatnonzero(wj_full > 0.0)
                wj = wj_full[idx]

            mass_j = float(stats.mass[j])
            if len(idx) == 0 or mass_j <= 0.0:
                continue
            a = wj / mass_j
            sum_a2 = float(np.dot(a, a))
            dx = X_arr[idx] - stats.mean[j]  # (k, d)
            dy = Y_arr[idx] - float(stats.S[j])  # (k,)
            # z_{ji} = a_{ji} Phi_j (X_i - mean_j)  (or scaled by mass_j if not normalized)
            scale = 1.0 if normalized else mass_j
            proj = dx @ Phi[j].T  # (k, p)
            z = (a * scale)[:, None] * proj  # (k, p)

            if mode == "hollow_kappa":
                kappa = 1.0 - 2.0 * a + sum_a2
                total_active += len(idx)
                clamped_count += int(np.count_nonzero(kappa < kappa_floor))
                kappa_safe = np.maximum(kappa, kappa_floor)
                coeff = (dy * dy) / kappa_safe
                D_j = (z * coeff[:, None]).T @ z
            elif mode == "hollow_raw":
                coeff = dy * dy
                D_j = (z * coeff[:, None]).T @ z
            else:
                # Residual-based debiasing using fixed previous basis B_prev (d, m).
                if B_prev is not None and len(idx) > B_prev.shape[1] + 1:
                    dz = dx @ B_prev  # (k, m)
                    m_b = B_prev.shape[1]
                    G_loc = (dz * a[:, None]).T @ dz
                    reg = 1e-6 * max(1.0, float(np.trace(G_loc)) / m_b)
                    G_loc_reg = G_loc + reg * np.eye(m_b)
                    c_loc = np.linalg.solve(G_loc_reg, dz.T @ (a * dy))
                    res = dy - dz @ c_loc
                    # Leverage h_{ji} = a_{ji} + a_{ji} dz_i^T G_loc^{-1} dz_i
                    Ginv_dz = np.linalg.solve(G_loc_reg, dz.T)  # (m, k)
                    lev = a * (1.0 + np.sum(dz.T * Ginv_dz, axis=0))
                else:
                    res = dy
                    lev = a

                if mode == "hollow_resid":
                    denom = 1.0 - lev
                    total_active += len(idx)
                    clamped_count += int(np.count_nonzero(denom < 0.1))
                    coeff = (res * res) / np.maximum(denom, 0.1)
                    D_j = (z * coeff[:, None]).T @ z
                else:
                    # hollow_pool: pooled effective variance sigma_eff_j^2 * sum_i z_{ji} z_{ji}^T
                    eff_df = max(1.0 - float(np.sum(a * lev)), 0.1)
                    # Note: for WLS with normalized weights a_i, E[sum a_i r_i^2] = sigma^2 * (1 - tr(H_w))
                    # Exact tr(H_w) = sum_i a_i + sum_i a_i^2 dz_i^T G^{-1} dz_i? Wait:
                    # E[sum_i a_i r_i^2] = sigma^2 * (1 - sum_i a_i^2 - tr(G^{-1} sum_i a_i^2 dz_i dz_i^T))
                    # Let's use the exact formula: 1 - sum(a * lev) == 1 - sum_i a_i^2 (1 + dz_i^T G^{-1} dz_i)!
                    sigma2_eff_j = float(np.sum(a * (res * res))) / eff_df
                    D_j = sigma2_eff_j * (z.T @ z)

            S_mat[j] = np.outer(stats.I[j], stats.I[j]) - D_j

        clamped_frac = clamped_count / max(total_active, 1)
        return stats, UStatPayload(
            S_mat=S_mat, mode=mode, clamped_kappa_frac=clamped_frac
        )

    if mode == "split_k":
        if n_folds < 2:
            raise ValueError("n_folds must be >= 2 for split_k")
        rng = np.random.default_rng(fold_seed)
        folds = rng.permutation(n) % n_folds
        skipped = 0
        for j in range(J):
            if is_sparse:
                row = weights.getrow(j)  # type: ignore[union-attr]
                idx = row.indices
                wj = row.data
            else:
                assert W_dense is not None
                wj_full = W_dense[j]
                idx = np.flatnonzero(wj_full > 0.0)
                wj = wj_full[idx]

            mass_j = float(stats.mass[j])
            if len(idx) < 2 or mass_j <= 0.0:
                skipped += 1
                continue

            fold_I_list = []
            scale = 1.0 if normalized else mass_j
            for b in range(n_folds):
                mask = folds[idx] == b
                if int(np.count_nonzero(mask)) < 2:
                    continue
                idx_b = idx[mask]
                w_b = wj[mask]
                m_b = float(np.sum(w_b))
                if m_b <= 0.0:
                    continue
                a_b = w_b / m_b
                mean_x_b = a_b @ X_arr[idx_b]
                mean_y_b = float(a_b @ Y_arr[idx_b])
                dx_b = X_arr[idx_b] - mean_x_b
                dy_b = Y_arr[idx_b] - mean_y_b
                proj_b = dx_b @ Phi[j].T  # (k_b, p)
                I_b = (a_b * dy_b * scale) @ proj_b  # (p,)
                fold_I_list.append(I_b)

            K_j = len(fold_I_list)
            if K_j < 2:
                skipped += 1
                continue
            F_mat = np.stack(fold_I_list, axis=0)  # (K_j, p)
            sum_I = np.sum(F_mat, axis=0)
            S_mat[j] = (np.outer(sum_I, sum_I) - F_mat.T @ F_mat) / (K_j * (K_j - 1))

        return stats, UStatPayload(S_mat=S_mat, mode=mode, skipped_centers=skipped)

    raise ValueError(f"unknown U-stat mode: {mode}")


def _polar_retract(Y: np.ndarray, step: np.ndarray) -> np.ndarray:
    """Smooth polar retraction onto St(d, m)."""
    u, _, vt = np.linalg.svd(Y + step, full_matrices=False)
    return u @ vt


def _val_and_grad(
    Y: np.ndarray,
    U: np.ndarray,
    S_mat: np.ndarray,
    mass: np.ndarray,
    local_ridge: float,
) -> tuple[float, np.ndarray]:
    """Compute J(Y) = -sum_j N_j tr(P_{U_j Y} S_j) and its Riemannian gradient."""
    J, p, m = U.shape[0], U.shape[1], Y.shape[1]
    M = np.einsum("jpd,dm->jpm", U, Y)  # (J, p, m)
    G = np.einsum("jpm,jpn->jmn", M, M)  # (J, m, m)
    # Add small scale-aware ridge guard for numerical stability.
    eye = np.eye(m, dtype=float)[None, :, :]
    ridge_vec = np.maximum(
        local_ridge,
        1e-12 * np.maximum(1.0, np.trace(G, axis1=1, axis2=2) / m),
    )
    G_reg = G + ridge_vec[:, None, None] * eye

    # W = M G^{-1}  (J, p, m)
    W = np.linalg.solve(G_reg, M.swapaxes(1, 2)).swapaxes(1, 2)
    SW = np.einsum("jpq,jqm->jpm", S_mat, W)  # (J, p, m)
    B = np.einsum("jpm,jpn->jmn", M, SW)  # (J, m, m)
    val = -float(np.sum(mass * np.trace(B, axis1=1, axis2=2)))

    # R = (I - M G^{-1} M^T) S W = SW - W B
    R = SW - np.einsum("jpm,jmn->jpn", W, B)  # (J, p, m)
    egrad = np.einsum("j,jpd,jpm->dm", -2.0 * mass, U, R)
    rgrad = egrad - Y @ (Y.T @ egrad)
    return val, rgrad


def solve_ustat_grassmann(
    initial_index: np.ndarray,
    U: np.ndarray,
    I: np.ndarray,
    S_mat: np.ndarray,
    *,
    mass: np.ndarray | None = None,
    local_ridge: float = 0.0,
    max_iter: int = 50,
    tol: float = 1e-6,
    lbfgs_m: int = 8,
    debias_spectrum: bool = False,
) -> HPAOResult:
    """Riemannian L-BFGS solver on Gr(d, m) for general symmetric S_j."""
    Y = np.asarray(initial_index, dtype=float).T  # (d, m)
    Y, _ = np.linalg.qr(Y, mode="reduced")
    J = U.shape[0]
    m = Y.shape[1]
    w_mass = np.ones(J, dtype=float) if mass is None else np.asarray(mass, dtype=float)

    val, grad = _val_and_grad(Y, U, S_mat, w_mass, local_ridge)
    init_val = val
    init_gnorm = float(np.linalg.norm(grad))

    s_hist: list[np.ndarray] = []
    y_hist: list[np.ndarray] = []
    rho_hist: list[float] = []

    iters = 0
    for it in range(max_iter):
        gnorm = float(np.linalg.norm(grad))
        if gnorm <= tol * max(1.0, init_gnorm):
            break

        # Two-loop L-BFGS recursion on the tangent space at Y.
        q = grad.copy()
        alphas: list[float] = []
        for s_i, y_i, rho_i in zip(
            reversed(s_hist), reversed(y_hist), reversed(rho_hist), strict=True
        ):
            a_i = rho_i * float(np.sum(s_i * q))
            alphas.append(a_i)
            q = q - a_i * y_i

        if s_hist:
            sy = float(np.sum(s_hist[-1] * y_hist[-1]))
            yy = float(np.sum(y_hist[-1] * y_hist[-1]))
            gamma = sy / max(yy, 1e-30)
        else:
            gamma = 1.0 / max(gnorm, 1.0)
        r = gamma * q
        for s_i, y_i, rho_i, a_i in zip(
            s_hist, y_hist, rho_hist, reversed(alphas), strict=True
        ):
            b_i = rho_i * float(np.sum(y_i * r))
            r = r + s_i * (a_i - b_i)

        direction = -r
        # Ensure horizontal & descent direction.
        direction = direction - Y @ (Y.T @ direction)
        slope = float(np.sum(grad * direction))
        if slope >= -1e-14 * gnorm * float(np.linalg.norm(direction)):
            direction = -grad
            slope = -(gnorm * gnorm)
            s_hist.clear()
            y_hist.clear()
            rho_hist.clear()

        # Armijo backtracking line search.
        step_size = 1.0
        accepted = False
        Y_new = Y
        val_new = val
        grad_new = grad
        for _ in range(25):
            Y_try = _polar_retract(Y, step_size * direction)
            val_try, grad_try = _val_and_grad(Y_try, U, S_mat, w_mass, local_ridge)
            if np.isfinite(val_try) and val_try <= val + 1e-4 * step_size * slope:
                Y_new = Y_try
                val_new = val_try
                grad_new = grad_try
                accepted = True
                break
            step_size *= 0.5

        if not accepted:
            break

        # Vector transport s_k and old grad to T_{Y_new} Gr(d, m).
        s_k = step_size * direction
        s_k = s_k - Y_new @ (Y_new.T @ s_k)
        grad_tr = grad - Y_new @ (Y_new.T @ grad)
        y_k = grad_new - grad_tr

        sy = float(np.sum(s_k * y_k))
        if sy > 1e-12 * float(np.linalg.norm(s_k)) * float(np.linalg.norm(y_k)):
            if len(s_hist) >= lbfgs_m:
                s_hist.pop(0)
                y_hist.pop(0)
                rho_hist.pop(0)
            s_hist.append(s_k)
            y_hist.append(y_k)
            rho_hist.append(1.0 / sy)

        # Transport existing history to new tangent space.
        for idx_h in range(len(s_hist) - 1):
            s_hist[idx_h] = s_hist[idx_h] - Y_new @ (Y_new.T @ s_hist[idx_h])
            y_hist[idx_h] = y_hist[idx_h] - Y_new @ (Y_new.T @ y_hist[idx_h])

        Y = Y_new
        val = val_new
        grad = grad_new
        iters = it + 1

    # Compute local slopes c_j = (M_j^T M_j + tau I)^{-1} M_j^T I_j.
    M = np.einsum("jpd,dm->jpm", U, Y)
    G = np.einsum("jpm,jpn->jmn", M, M)
    eye = np.eye(m, dtype=float)[None, :, :]
    ridge_vec = np.maximum(
        local_ridge,
        1e-12 * np.maximum(1.0, np.trace(G, axis1=1, axis2=2) / m),
    )
    G_reg = G + ridge_vec[:, None, None] * eye
    rhs = np.einsum("jpm,jp->jm", M, I)
    coeffs = np.linalg.solve(G_reg, rhs[..., None]).squeeze(-1)  # (J, m)

    # Optional: debiased canonical spectrum via C_U = sum_j N_j G_j^{-1} M_j^T S_j M_j G_j^{-1}.
    if debias_spectrum:
        W = np.linalg.solve(G_reg, M.swapaxes(1, 2)).swapaxes(1, 2)
        C_u = np.einsum("j,jpm,jpq,jqn->mn", w_mass, W, S_mat, W)
        C_u = 0.5 * (C_u + C_u.T)
        evals, evecs = np.linalg.eigh(C_u)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        evecs = evecs[:, order]
        # Floor negative debiased eigenvalues gently while preserving relative order.
        top = max(float(evals[0]), 1e-12)
        evals_pos = np.maximum(evals, 1e-4 * top)
        # Rotate Y so columns align with C_u eigenvectors and encode debiased spectrum
        # into pseudo-coefficients scaled so canonical_index reproduces evals_pos.
        Y = Y @ evecs
        coeffs_rot = coeffs @ evecs
        raw_gram = np.einsum("j,jm,jn->mn", w_mass, coeffs_rot, coeffs_rot)
        raw_diag = np.maximum(np.diag(raw_gram), 1e-15)
        coeffs = coeffs_rot * np.sqrt(evals_pos / raw_diag)[None, :]

    diagnostics: dict[str, Any] = {
        "initial_objective": init_val,
        "final_objective": val,
        "grad_norm": float(np.linalg.norm(grad)),
        "iterations": iters,
    }
    return HPAOResult(
        index=Y.T,
        coefficients=coeffs,
        diagnostics=diagnostics,
    )
