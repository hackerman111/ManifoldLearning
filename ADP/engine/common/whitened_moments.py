"""Thin-SVD whitened directional moments for noise-corrected ADP (Formula (1))."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy.sparse import csr_matrix

from ...core.ADP_Statistic import ADP_Statistics
from . import utils


@dataclass(frozen=True, slots=True)
class WhitenedMomentsDiagnostics:
    """Per-step diagnostics for whitened directional moment extraction."""

    active_windows: int
    total_windows: int
    dropped_windows: int
    mean_rank: float
    min_rank: int
    max_rank: int
    full_row_space: bool


def calculate_whitened_statistics(
    X: np.ndarray,
    Y: np.ndarray,
    weights: np.ndarray | csr_matrix | Iterator[tuple[int, np.ndarray]],
    directions: np.ndarray | None,
    *,
    index_dim: int,
    n_centers: int | None = None,
    batch_size: int = 32,
    scale: str = "unit",
    rank_rtol: float = 1e-10,
) -> tuple[ADP_Statistics | None, np.ndarray, WhitenedMomentsDiagnostics]:
    """Compute whitened directional moments ``(I_tilde, U_tilde)`` via thin SVD.

    For each center ``j`` with positive-weight neighbors ``(x, y)``, normalized
    weights ``a = w / N_j`` and local mean ``M_j = a^T x``:

        L_j = Phi_j (x - 1 M_j^T)^T diag(a)      (or (x - 1 M_j^T)^T diag(a)
                                                   when ``directions is None``)
        L_j = W_j D_j V_j^T   (keeping r_j singular values > rank_rtol * s_1)

    Windows with ``len(ix) < index_dim + 2`` or ``r_j <= index_dim`` are dropped.
    For retained windows:

        scale="unit":  I_tilde_j = V_j^T y / sqrt(N_j), U_tilde_j = V_j^T x / sqrt(N_j)
        scale="mass":  I_tilde_j = V_j^T y,             U_tilde_j = V_j^T x

    Zero-padding rows ``r_j : rmax`` leaves both the profiled loss and normal
    equations unchanged. Returns ``(stats_or_none, full_response_mean, diagnostics)``.
    """
    utils._check_batch_size(batch_size)
    if scale not in {"unit", "mass"}:
        raise ValueError("scale must be 'unit' or 'mass'")
    if not np.isfinite(rank_rtol) or not (0.0 < rank_rtol < 1.0):
        raise ValueError("rank_rtol must lie strictly in (0, 1)")
    if isinstance(index_dim, bool) or not isinstance(index_dim, (int, np.integer)):
        raise TypeError("index_dim must be an integer")
    index_dim = int(index_dim)
    if index_dim < 1:
        raise ValueError("index_dim must be positive")

    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2 or Y.ndim != 1 or len(X) != len(Y):
        raise ValueError("X must be 2D and Y must be 1D with matching length")
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Y))):
        raise ValueError("X and Y must contain only finite values")
    n, d = X.shape
    if not index_dim < d:
        raise ValueError("index_dim must be strictly less than d")

    full_row_space = directions is None
    if directions is not None:
        Phi = np.asarray(directions, dtype=float)
        if Phi.ndim != 3 or Phi.shape[2] != d:
            raise ValueError("directions must have shape (J, q, d)")
        if not np.all(np.isfinite(Phi)):
            raise ValueError("directions must contain only finite values")
        J, q, _ = Phi.shape
        if n_centers is not None and n_centers != J:
            raise ValueError("directions length does not match n_centers")
        rmax = min(q, d)
    else:
        Phi = None
        if n_centers is None:
            if isinstance(weights, (np.ndarray, csr_matrix)):
                J = int(weights.shape[0])
            else:
                raise ValueError("n_centers is required when directions is None")
        else:
            J = int(n_centers)
        rmax = d

    I_buf = np.zeros((J, rmax), dtype=float)
    U_buf = np.zeros((J, rmax, d), dtype=float)
    mass_buf = np.zeros(J, dtype=float)
    mean_buf = np.zeros((J, d), dtype=float)
    n_eff_buf = np.zeros(J, dtype=float)
    eta_buf = np.zeros((J, rmax), dtype=float)
    y_bar_full = np.empty(J, dtype=float)
    ranks = np.zeros(J, dtype=int)
    active = np.zeros(J, dtype=bool)

    if isinstance(weights, csr_matrix):
        sparse_weights = csr_matrix(weights, copy=True)
        if sparse_weights.shape != (J, n):
            raise ValueError("sparse weights must have shape (J, n)")
        sparse_weights.sum_duplicates()
        sparse_weights.eliminate_zeros()
        blocks: Iterator[tuple[int, np.ndarray | csr_matrix]] = (
            (s, sparse_weights[s : s + batch_size]) for s in range(0, J, batch_size)
        )
    else:
        blocks = utils._weight_blocks(weights, J, n, batch_size)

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
            W, mass_block = utils._prepare_weight_block(W, n)

        block_len = cast(tuple[int, int], W.shape)[0]
        stop = start + block_len

        for offset in range(block_len):
            j = start + offset
            if isinstance(W, csr_matrix):
                section = slice(W.indptr[offset], W.indptr[offset + 1])
                indices = W.indices[section]
                w_local = W.data[section]
            else:
                indices = np.flatnonzero(W[offset])
                w_local = W[offset, indices]

            N_j = float(mass_block[offset])
            a = w_local / N_j
            local_X = X[indices]
            local_Y = Y[indices]
            local_mean = a @ local_X
            local_y_bar = float(a @ local_Y)
            y_bar_full[j] = local_y_bar
            mean_buf[j] = local_mean
            n_eff_buf[j] = float(1.0 / (a @ a))

            if len(indices) < index_dim + 2:
                continue

            centered_X = local_X - local_mean
            L = centered_X.T * a
            if Phi is not None:
                L = Phi[j] @ L

            _, s, Vt = np.linalg.svd(L, full_matrices=False)
            if s.size == 0 or s[0] <= 0.0:
                continue
            r_j = int(np.count_nonzero(s > rank_rtol * s[0]))
            if r_j <= index_dim:
                continue

            V_r = Vt[:r_j]
            # V_r @ 1 == 0 because L @ 1 == 0, so subtracting local_mean / local_y_bar
            # is mathematically identical and improves conditioning for shifted data.
            scale_factor = (1.0 / np.sqrt(N_j)) if scale == "unit" else 1.0
            U_buf[j, :r_j] = (V_r @ centered_X) * scale_factor
            I_buf[j, :r_j] = (V_r @ (local_Y - local_y_bar)) * scale_factor
            mass_buf[j] = N_j
            ranks[j] = r_j
            active[j] = True

        expected_start = stop

    utils.require(expected_start == J, "weight blocks do not cover all centers")

    active_count = int(np.count_nonzero(active))
    if active_count == 0:
        diag = WhitenedMomentsDiagnostics(
            active_windows=0,
            total_windows=J,
            dropped_windows=J,
            mean_rank=0.0,
            min_rank=0,
            max_rank=0,
            full_row_space=full_row_space,
        )
        return None, y_bar_full, diag

    active_ranks = ranks[active]
    diag = WhitenedMomentsDiagnostics(
        active_windows=active_count,
        total_windows=J,
        dropped_windows=J - active_count,
        mean_rank=float(np.mean(active_ranks)),
        min_rank=int(np.min(active_ranks)),
        max_rank=int(np.max(active_ranks)),
        full_row_space=full_row_space,
    )
    stats = ADP_Statistics(
        I=I_buf[active],
        U=U_buf[active],
        mass=mass_buf[active],
        mean=mean_buf[active],
        n_eff=n_eff_buf[active],
        eta=eta_buf[active],
        S=y_bar_full[active],
    )
    return stats, y_bar_full, diag
