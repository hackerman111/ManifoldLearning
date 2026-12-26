"""Direct local-linear WLS solver without directional average-derivative projection.

Minimizes the weighted local-linear least-squares objective directly on the
centered observations (X_i - X_bar_j, Y_i - Y_bar_j) inside the same
structure-adaptive anisotropic outer loop as ADP:

    L_WLS(B, (c_j)) = sum_{j in J} sum_{i in I} w_{ij}
                      * ((Y_i - Y_bar_j) - (X_i - X_bar_j)^T B^T c_j)^2

using alternating optimization (AO) with proximal stabilization
``lambda_prox * ||B - P_init||_F^2`` and SVD canonicalization of
``J_EDR = B^T (sum_j N_j c_j c_j^T) B``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from scipy import linalg as scipy_linalg
from scipy.sparse import csr_matrix, vstack as sparse_vstack

from ..engine.common import utils
from .LSMR import HPAOResult


@dataclass(frozen=True, slots=True)
class DirectWLSContext:
    """Precomputed centered data and sparse local weights for Direct WLS."""

    X_c: np.ndarray  # (n, d) globally centered X
    Y_c: np.ndarray  # (n,) globally centered Y
    W: csr_matrix  # (J, n) nonnegative local weights
    mass: np.ndarray  # (J,) local mass N_j = sum_i w_{ij}
    X_bar: np.ndarray  # (J, d) local weighted mean of X_c
    Y_bar: np.ndarray  # (J,) local weighted mean of Y_c
    S: np.ndarray  # (J,) local weighted mean of original Y


def build_direct_wls_context(
    X: np.ndarray,
    Y: np.ndarray,
    weights: np.ndarray | csr_matrix | Iterable[tuple[int, np.ndarray]],
    total_centers: int,
) -> DirectWLSContext:
    """Build sparse CSR weight representation and local weighted means.

    Globally shifts X and Y before local centering to reduce floating-point
    cancellation while keeping (X_i - X_bar_j) and (Y_i - Y_bar_j) exact.
    """
    X, Y = utils._prepare_xy(X, Y, require_overdetermined=False)
    n, d = X.shape
    if total_centers < 1:
        raise ValueError("total_centers must be positive")

    x_global_mean = np.mean(X, axis=0)
    y_global_mean = float(np.mean(Y))
    X_c = X - x_global_mean
    Y_c = Y - y_global_mean

    if isinstance(weights, csr_matrix):
        W = csr_matrix(weights, dtype=float, copy=True)
        if W.shape != (total_centers, n):
            raise ValueError("sparse weights must have shape (J, n)")
        W.sum_duplicates()
        W.eliminate_zeros()
        if np.any(~np.isfinite(W.data)) or np.any(W.data < 0.0):
            raise ValueError("weights must be finite and nonnegative")
    elif isinstance(weights, np.ndarray):
        W_dense = utils._finite_real_array(weights, "weights")
        if W_dense.shape != (total_centers, n):
            raise ValueError("weights must have shape (J, n)")
        if np.any(W_dense < 0.0):
            raise ValueError("weights must be nonnegative")
        W = csr_matrix(W_dense)
        W.eliminate_zeros()
    else:
        blocks: list[csr_matrix] = []
        expected_start = 0
        for start, block in weights:
            utils._check_weight_block_order(start, expected_start, total_centers)
            if isinstance(block, csr_matrix):
                blk = csr_matrix(block, dtype=float, copy=True)
                blk.sum_duplicates()
                blk.eliminate_zeros()
                if blk.shape[1] != n:
                    raise ValueError("weight block column count must match n")
                if np.any(~np.isfinite(blk.data)) or np.any(blk.data < 0.0):
                    raise ValueError("weights must be finite and nonnegative")
            else:
                arr = utils._finite_real_array(block, "weights")
                if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] != n:
                    raise ValueError("weight blocks must have shape (B, n)")
                if np.any(arr < 0.0):
                    raise ValueError("weights must be nonnegative")
                blk = csr_matrix(arr)
                blk.eliminate_zeros()
            blocks.append(blk)
            expected_start += blk.shape[0]
        if expected_start != total_centers:
            raise ValueError("weight blocks do not cover all centers")
        W = sparse_vstack(blocks, format="csr")

    mass = np.asarray(W.sum(axis=1), dtype=float).ravel()
    if np.any(~np.isfinite(mass)) or np.any(mass <= 0.0):
        raise ValueError("local mass must be finite and positive")

    inv_mass = 1.0 / mass
    X_bar = (W @ X_c) * inv_mass[:, None]
    Y_bar = (W @ Y_c) * inv_mass
    S = Y_bar + y_global_mean

    return DirectWLSContext(
        X_c=X_c,
        Y_c=Y_c,
        W=W,
        mass=mass,
        X_bar=X_bar,
        Y_bar=Y_bar,
        S=S,
    )


def _local_refit_and_loss(
    context: DirectWLSContext,
    P: np.ndarray,
    local_ridge: float,
    *,
    edge_chunk_centers: int = 256,
) -> tuple[np.ndarray, float, int]:
    """Solve exact local WLS for c_j given row-orthonormal P (m, d).

    Computes centered local projected covariance G_j and cross-covariance r_j
    directly on CSR edges in chunks to avoid catastrophic cancellation and keep
    peak memory bounded.
    """
    m = P.shape[0]
    J = context.mass.shape[0]
    Z = context.X_c @ P.T  # (n, m)
    Z_bar = context.X_bar @ P.T  # (J, m)

    G = np.zeros((J, m, m), dtype=float)
    r = np.zeros((J, m), dtype=float)
    W = context.W
    indptr = W.indptr
    indices = W.indices
    data = W.data

    for start in range(0, J, edge_chunk_centers):
        stop = min(J, start + edge_chunk_centers)
        edge_start = int(indptr[start])
        edge_stop = int(indptr[stop])
        if edge_start == edge_stop:
            continue
        counts = np.diff(indptr[start : stop + 1])
        local_rows = np.repeat(np.arange(stop - start), counts)
        cols = indices[edge_start:edge_stop]
        w_e = data[edge_start:edge_stop]
        dZ = Z[cols] - Z_bar[start + local_rows]  # (E, m)
        dY = context.Y_c[cols] - context.Y_bar[start + local_rows]  # (E,)
        wdZ = w_e[:, None] * dZ  # (E, m)

        # Accumulate per-center G_j and r_j using bincount / reduceat.
        # Reduceat requires non-empty segments, so handle via np.add.at on
        # chunk-local indices (small chunk size, exact, zero empty-row pitfalls).
        chunk_r = np.zeros((stop - start, m), dtype=float)
        np.add.at(chunk_r, local_rows, wdZ * dY[:, None])
        r[start:stop] = chunk_r

        chunk_G = np.zeros((stop - start, m, m), dtype=float)
        np.add.at(chunk_G, local_rows, wdZ[:, :, None] * dZ[:, None, :])
        G[start:stop] = chunk_G

    eps = np.finfo(float).eps
    if m == 1:
        g_val = G[:, 0, 0]
        denom = g_val + local_ridge
        cutoff = eps * np.maximum(1.0, context.mass)
        valid = denom > cutoff
        coeffs = np.zeros((J, 1), dtype=float)
        coeffs[valid, 0] = r[valid, 0] / denom[valid]
        rank_loss = int(np.count_nonzero(~valid))
    else:
        G_sym = 0.5 * (G + np.swapaxes(G, 1, 2))
        vals, vecs = np.linalg.eigh(G_sym)  # (J, m), (J, m, m)
        vals = np.maximum(vals, 0.0)
        max_vals = vals[:, -1:]
        cutoff = eps * m * np.maximum(max_vals, 1e-30)
        if local_ridge > 0.0:
            inv_vals = 1.0 / (vals + local_ridge)
            rank_loss = int(np.count_nonzero(vals[:, 0] <= cutoff[:, 0]))
        else:
            keep = vals > cutoff
            inv_vals = np.where(keep, 1.0 / np.where(keep, vals, 1.0), 0.0)
            rank_loss = int(np.count_nonzero(np.any(~keep, axis=1)))
        proj_r = np.einsum("jma,jm->ja", vecs, r)
        coeffs = np.einsum("jma,ja->jm", vecs, proj_r * inv_vals)

    # Exact centered WLS loss = sum_{j,i} w_{ij} (dY_{ij} - dZ_{ij}^T c_j)^2.
    loss = _evaluate_loss(context, Z, Z_bar, coeffs, edge_chunk_centers=edge_chunk_centers)
    return coeffs, loss, rank_loss


def _evaluate_loss(
    context: DirectWLSContext,
    Z: np.ndarray,
    Z_bar: np.ndarray,
    coeffs: np.ndarray,
    *,
    edge_chunk_centers: int = 256,
) -> float:
    """Evaluate exact nonnegative WLS loss sum_{j,i} w_{ij} (dY_{ij} - dZ_{ij}^T c_j)^2."""
    J = context.mass.shape[0]
    W = context.W
    indptr = W.indptr
    indices = W.indices
    data = W.data
    total = 0.0
    for start in range(0, J, edge_chunk_centers):
        stop = min(J, start + edge_chunk_centers)
        edge_start = int(indptr[start])
        edge_stop = int(indptr[stop])
        if edge_start == edge_stop:
            continue
        counts = np.diff(indptr[start : stop + 1])
        rows = start + np.repeat(np.arange(stop - start), counts)
        cols = indices[edge_start:edge_stop]
        w_e = data[edge_start:edge_stop]
        dZ = Z[cols] - Z_bar[rows]
        dY = context.Y_c[cols] - context.Y_bar[rows]
        pred = np.einsum("em,em->e", dZ, coeffs[rows])
        resid = dY - pred
        total += float(np.dot(w_e, resid * resid))
    return total


def _solve_B_step(
    context: DirectWLSContext,
    coeffs: np.ndarray,
    P_init: np.ndarray,
    lambda_prox: float,
) -> np.ndarray:
    """Solve the quadratic B-subproblem for B in R^{m x d}.

    Minimizes:
        sum_{j,i} w_{ij} ((Y_{c,i} - Y_bar_j) - (X_{c,i} - X_bar_j)^T B^T c_j)^2
        + lambda_prox * ||B - P_init||_F^2
    """
    m, d = P_init.shape
    X_c = context.X_c
    Y_c = context.Y_c
    X_bar = context.X_bar
    Y_bar = context.Y_bar
    mass = context.mass
    WT = context.W.T  # (n, J)

    H = np.zeros((m * d, m * d), dtype=float)
    for a in range(m):
        ca = coeffs[:, a]
        for b in range(a, m):
            gamma = ca * coeffs[:, b]  # (J,)
            omega = WT @ gamma  # (n,)
            block = (X_c * omega[:, None]).T @ X_c - (
                X_bar * (mass * gamma)[:, None]
            ).T @ X_bar
            if a == b and lambda_prox > 0.0:
                block.flat[:: d + 1] += lambda_prox
            sa = slice(a * d, (a + 1) * d)
            sb = slice(b * d, (b + 1) * d)
            H[sa, sb] = block
            if a != b:
                H[sb, sa] = block.T

    H = 0.5 * (H + H.T)

    # RHS: sum_j c_{ja} sum_i w_{ij} (X_{c,i} - X_bar_j)(Y_{c,i} - Y_bar_j) + lambda P_init^T
    WT_C = WT @ coeffs  # (n, m)
    R = (X_c * Y_c[:, None]).T @ WT_C - (X_bar * (mass * Y_bar)[:, None]).T @ coeffs
    if lambda_prox > 0.0:
        R = R + lambda_prox * P_init.T
    rhs = R.T.reshape(m * d)  # block a = R[:, a]

    try:
        factor, lower = scipy_linalg.cho_factor(H, lower=True, check_finite=False)
        sol = scipy_linalg.cho_solve((factor, lower), rhs, check_finite=False)
    except scipy_linalg.LinAlgError:
        sol, _, _, _ = np.linalg.lstsq(H, rhs, rcond=None)

    return sol.reshape(m, d)


def _canonicalize_B(
    B: np.ndarray,
    coeffs: np.ndarray,
    mass: np.ndarray,
    prior: np.ndarray,
) -> np.ndarray:
    """Project B (m, d) onto St(d, m) via SVD of J_EDR = B^T (sum_j N_j c_j c_j^T) B."""
    m, _ = B.shape
    if m == 1:
        vec = B[0]
        norm = float(np.linalg.norm(vec))
        if not np.isfinite(norm) or norm == 0.0:
            return prior.copy()
        out = vec / norm
        if float(np.dot(out, prior[0])) < 0.0:
            out = -out
        return out[None, :]

    # QR of B^T = Q R, then SVD of (sqrt(N) * C) @ R^T avoids forming d x d J_EDR.
    Q, R = np.linalg.qr(B.T, mode="reduced")  # Q: (d, m), R: (m, m)
    weighted_C = np.sqrt(mass)[:, None] * coeffs  # (J, m)
    small = weighted_C @ R.T  # (J, m)
    _, singular, right_t = np.linalg.svd(small, full_matrices=False)
    cutoff = np.finfo(float).eps * max(small.shape) * (singular[0] if len(singular) else 0.0)
    if len(singular) < m or singular[m - 1] <= cutoff:
        # Fallback: orthonormalize B directly via polar/SVD if J_EDR is rank-deficient.
        left, _, right_b = np.linalg.svd(B, full_matrices=False)
        if left.shape[0] == m and right_b.shape[0] == m:
            return left @ right_b
        return prior.copy()
    return right_t @ Q.T


def solve(
    index_init: np.ndarray,
    context: DirectWLSContext,
    *,
    lambda_prox: float = 0.05,
    max_steps: int = 5,
    tol: float = 1e-6,
    local_ridge: float = 0.0,
) -> HPAOResult:
    """Solve Direct Local-Linear WLS via Alternating Optimization (AO).

    Matches the AO structure of ``multiindex.tex`` (Sections SLLaltern & SaltMI)
    without directional averaging (no random directions Phi, no I_{j,phi}/U_{j,phi}).
    Single-index input has shape ``(d,)``; multi-index input has shape ``(m, d)``.
    """
    if not isinstance(context, DirectWLSContext):
        raise TypeError("context must be DirectWLSContext")
    if not np.isfinite(lambda_prox) or lambda_prox < 0.0:
        raise ValueError("lambda_prox must be finite and nonnegative")
    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)) or max_steps < 1:
        raise ValueError("max_steps must be a positive integer")
    if not np.isfinite(tol) or tol <= 0.0:
        raise ValueError("tol must be finite and positive")
    if not np.isfinite(local_ridge) or local_ridge < 0.0:
        raise ValueError("local_ridge must be finite and nonnegative")

    idx_arr = np.array(index_init, dtype=float, copy=True)
    single_mode = idx_arr.ndim == 1
    if single_mode:
        norm = float(np.linalg.norm(idx_arr))
        if not np.isfinite(norm) or norm == 0.0:
            raise ValueError("index_init must be finite and nonzero")
        P = (idx_arr / norm)[None, :]
    elif idx_arr.ndim == 2:
        # Ensure row-orthonormal starting point.
        Q, _ = np.linalg.qr(idx_arr.T, mode="reduced")
        P = Q.T
    else:
        raise ValueError("index_init must be 1D (single) or 2D (multi)")

    m, d = P.shape
    if d != context.X_c.shape[1]:
        raise ValueError("index_init dimension does not match X")

    coeffs, loss, rank_loss = _local_refit_and_loss(context, P, local_ridge)
    loss_history = [loss]
    rank_loss_history = [rank_loss]
    step_changes: list[float] = []
    accepted_steps = 0

    for _ in range(int(max_steps)):
        B_hat = _solve_B_step(context, coeffs, P, float(lambda_prox))
        P_next = _canonicalize_B(B_hat, coeffs, context.mass, P)
        # Subspace change: ||P_next (I - P^T P)||_F / sqrt(m)
        proj_diff = P_next - (P_next @ P.T) @ P
        change = float(np.linalg.norm(proj_diff, ord="fro") / np.sqrt(m))
        step_changes.append(change)
        P = P_next
        coeffs, loss, rank_loss = _local_refit_and_loss(context, P, local_ridge)
        loss_history.append(loss)
        rank_loss_history.append(rank_loss)
        accepted_steps += 1
        if change < tol:
            break

    out_index = P[0].copy() if single_mode else P.copy()
    out_coeffs = coeffs[:, 0].copy() if single_mode else coeffs.copy()
    diagnostics: dict[str, object] = {
        "solver": "direct_wls_ao",
        "accepted_steps": accepted_steps,
        "loss_initial": loss_history[0],
        "loss_final": loss_history[-1],
        "loss_history": loss_history,
        "rank_loss_final": rank_loss_history[-1],
        "step_change_final": step_changes[-1] if step_changes else 0.0,
    }
    return HPAOResult(index=out_index, coefficients=out_coeffs, diagnostics=diagnostics)
