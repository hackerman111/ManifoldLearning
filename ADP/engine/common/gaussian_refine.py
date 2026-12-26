"""Gaussian Hermite derivative averaging refinement and certified reference bounds.

Implements Sections 07-13 of ``ADP.tex``:
- ``average_step``, ``gaussian_columns``, ``refine_gaussian``: Formulas (8)-(10)
  for recovering lost weak directions under i.i.d. ``X ~ N(0, I_d)``.
- ``design_reference``, ``gaussian_reference``, ``safe_choice``: Formulas (12)-(13)
  and Theorem 4 for high-probability subspace guarantees and safe selection.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from itertools import combinations_with_replacement

import numpy as np

from ...core.ADP_Config import epanechnikov
from .calculus import pairwise_distance2, search_bandwidth


def subspace_distance_fast(left: np.ndarray, right: np.ndarray) -> float:
    """Normalized projector distance ``D(P, P') = ||(I - Q Q^T) B||_F / sqrt(m)``.

    Assumes ``left`` and ``right`` have orthonormal columns of shape ``(d, m)``.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    if left.ndim != 2 or right.ndim != 2 or left.shape != right.shape:
        raise ValueError("left and right must be 2D matrices of identical shape")
    return float(
        np.linalg.norm(right - left @ (left.T @ right)) / np.sqrt(right.shape[1])
    )


@lru_cache(maxsize=32)
def _hermite_indices(m: int, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Return multi-index power table and shifted-index lookup for derivatives."""
    powers = np.array(
        [
            np.bincount(k, minlength=m)
            for total in range(degree + 1)
            for k in combinations_with_replacement(range(m), total)
        ],
        dtype=int,
    )
    reverse = {tuple(row): idx for idx, row in enumerate(powers)}
    eye = np.eye(m, dtype=int)
    raised = np.array(
        [
            [reverse[tuple(row + e)] for e in eye]
            for row in powers
            if row.sum() < degree
        ],
        dtype=int,
    )
    return powers, raised


def _evaluate_hermites(z: np.ndarray, powers: np.ndarray, degree: int) -> np.ndarray:
    """Evaluate all orthonormal probabilists' Hermite polynomials up to ``degree``."""
    n, m = z.shape
    H = np.ones((m, degree + 1, n), dtype=float)
    H[:, 1] = z.T
    for t in range(2, degree + 1):
        H[:, t] = (H[:, 1] * H[:, t - 1] - np.sqrt(t - 1.0) * H[:, t - 2]) / np.sqrt(t)
    mat = H[0, powers[:, 0]].copy()
    for j in range(1, m):
        mat *= H[j, powers[:, j]]
    return mat.T


def gaussian_columns(
    X: np.ndarray,
    y: np.ndarray,
    m: int,
    *,
    seed: int = 1,
    kappa: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``m`` auxiliary Gaussian local moment columns ``S`` (Formula (9)).

    Requires ``X ~ N(0, I_d)`` and a ``seed`` independent of the sample ``(X, y)``.
    Returns ``(S, centers)`` with ``S.shape == (d, m)`` and ``centers.shape == (m, d)``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be 2D and y must be 1D with matching length")
    n, d = X.shape
    if isinstance(m, bool) or not isinstance(m, (int, np.integer)) or not (1 <= m < d):
        raise ValueError("m must be an integer with 1 <= m < d")
    m = int(m)
    a = (1.0 / np.sqrt(d)) if kappa is None else float(kappa)
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("kappa must be finite and positive")

    t = np.random.default_rng(seed).standard_normal((m, d))
    r2 = np.maximum(
        0.0,
        np.sum(X * X, axis=1)[:, None] + np.sum(t * t, axis=1) - 2.0 * (X @ t.T),
    )
    w = np.exp(-0.5 * a * r2) * (y - y.mean())[:, None] / (n * np.sqrt(m))
    S = (1.0 + a) * (X.T @ w) - a * t.T * w.sum(axis=0)
    return S, t


def average_step(
    X: np.ndarray,
    y: np.ndarray,
    Q: np.ndarray,
    *,
    degree: int = 5,
    order: int = 2,
    extra: np.ndarray | None = None,
    rtol: float = 0.0,
) -> np.ndarray:
    """Single Hermite derivative averaging step (Formulas (8) and (10)).

    Requires ``X ~ N(0, I_d)``. Pilot ``Q`` has orthonormal columns of shape ``(d, m)``.
    Returns updated orthonormal ``(d, m)`` basis (or a copy of ``Q`` if rank drops).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    Q = np.asarray(Q, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be 2D and y must be 1D with matching length")
    if Q.ndim != 2 or Q.shape[0] != X.shape[1] or not (1 <= Q.shape[1] < X.shape[1]):
        raise ValueError("Q must have shape (d, m) with 1 <= m < d")
    if not (0 <= order < degree):
        raise ValueError("require 0 <= order < degree")
    if not np.isfinite(rtol) or not (0.0 <= rtol < 1.0):
        raise ValueError("require 0 <= rtol < 1")

    n, m = len(y), Q.shape[1]
    powers, raised = _hermite_indices(m, degree)
    W = _evaluate_hermites(X @ Q, powers, degree)
    coef = np.linalg.lstsq(W, y, rcond=1e-12)[0]
    res = y - W @ coef
    grad = np.sqrt(powers[: len(raised)] + 1.0) * coef[raised]
    k = int(np.count_nonzero(powers.sum(axis=1) <= order))
    Z = W[:, :k]
    parallel = grad[:k].T
    V = X.T @ (res[:, None] * Z) / n
    M = Q @ parallel + (V - Q @ (Q.T @ V))
    if extra is not None:
        extra_arr = np.asarray(extra, dtype=float)
        if extra_arr.ndim != 2 or extra_arr.shape[0] != X.shape[1]:
            raise ValueError("extra must have shape (d, k)")
        M = np.column_stack((M, extra_arr))
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    if len(s) < m or s[0] == 0.0 or s[m - 1] <= rtol * s[0]:
        return Q.copy()
    return U[:, :m]


def refine_gaussian(
    X: np.ndarray,
    y: np.ndarray,
    Q: np.ndarray,
    *,
    degree: int = 5,
    orders: tuple[int, ...] = (2, 2, 4, 4),
    seed: int = 1,
    extra: bool = True,
    kappa: float | None = None,
    rtol: float = 1e-12,
) -> np.ndarray:
    """Iterated Hermite derivative averaging refinement for ``X ~ N(0, I_d)``.

    Re-estimates the degree-``degree`` Hermite regression at each order in
    ``orders`` while keeping the auxiliary Gaussian columns ``S`` fixed.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    Q_cur = np.array(Q, dtype=float, copy=True)
    S = (
        gaussian_columns(X, y, Q_cur.shape[1], seed=seed, kappa=kappa)[0]
        if extra
        else None
    )
    for order in orders:
        Q_cur = average_step(
            X,
            y,
            Q_cur,
            degree=degree,
            order=order,
            extra=S,
            rtol=rtol,
        )
    return Q_cur


def safe_choice(
    base: np.ndarray,
    candidates: Iterable[np.ndarray],
    reference: np.ndarray,
    radius: float,
) -> tuple[np.ndarray, float]:
    """Theorem 4 certified subspace selection relative to ``(reference, radius)``.

    Maximizes ``Delta(P) = D^2(P_0, R) - D^2(P, R) - 2 r D(P_0, P)`` over
    ``[reference, *candidates]``, keeping ``base`` if the maximum is nonpositive.
    Returns ``(selected_basis, certified_squared_gain)``.
    """
    if not np.isfinite(radius) or radius < 0.0:
        raise ValueError("radius must be finite and nonnegative")
    base = np.asarray(base, dtype=float)
    reference = np.asarray(reference, dtype=float)
    clipped_radius = min(1.0, float(radius))
    best = base
    gain = 0.0
    d0 = subspace_distance_fast(base, reference)
    for Q in (reference, *candidates):
        Q_arr = np.asarray(Q, dtype=float)
        delta = (
            d0**2
            - subspace_distance_fast(Q_arr, reference) ** 2
            - 2.0 * clipped_radius * subspace_distance_fast(base, Q_arr)
        )
        if delta > gain:
            best = Q_arr
            gain = float(delta)
    return best, gain


def gaussian_reference(
    X: np.ndarray,
    y: np.ndarray,
    m: int,
    *,
    risk: float = 0.05,
    seed: int = 1,
    kappa: float | None = None,
) -> tuple[np.ndarray, float]:
    """Smoothness-free Gaussian reference basis and radius (Section 13).

    Requires i.i.d. ``X ~ N(0, I_d)``, errors independent of ``X``, and a
    pre-specified ``seed`` independent of the data.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be 2D and y must be 1D with matching length")
    n, d = X.shape
    if not np.isfinite(risk) or not (0.0 < risk < 1.0):
        raise ValueError("risk must lie strictly in (0, 1)")
    a = (1.0 / np.sqrt(d)) if kappa is None else float(kappa)
    S, t = gaussian_columns(X, y, m, seed=seed, kappa=a)
    Q, s, _ = np.linalg.svd(S, full_matrices=False)
    variance = (1.0 + a) ** 2 * (d - m) + a * a * float(np.sum(t * t)) / m
    eta = float(np.linalg.norm(y - y.mean())) / n * np.sqrt(variance / risk)
    radius = min(1.0, eta / (np.sqrt(m) * float(s[-1]))) if s[-1] > 0.0 else 1.0
    return Q, float(radius)


def design_reference(
    X: np.ndarray,
    y: np.ndarray,
    m: int,
    *,
    lipschitz: float,
    sigma: float,
    risk: float = 0.05,
    mass: float | None = None,
    stride: int = 1,
    min_eigen: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Distribution-free fixed-design reference basis and radius (Section 12).

    ``lipschitz`` and ``sigma`` are known upper bounds on the gradient Lipschitz
    constant ``H`` and noise standard deviation ``sigma``. All window parameters
    must be chosen prior to inspecting ``y``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("X must be 2D and y must be 1D with matching length")
    n, d = X.shape
    if (
        isinstance(m, bool)
        or not isinstance(m, (int, np.integer))
        or not (0 < m < d)
        or not (0.0 < risk < 1.0)
        or not np.isfinite(lipschitz)
        or not np.isfinite(sigma)
        or min(sigma, lipschitz) < 0.0
        or not np.isfinite(min_eigen)
        or min_eigen <= 0.0
        or isinstance(stride, bool)
        or not isinstance(stride, (int, np.integer))
        or stride < 1
    ):
        raise ValueError("check dimensions and parameters for design_reference")
    m = int(m)
    stride = int(stride)
    target_mass = float(2 * d if mass is None else mass)
    if not (1.0 < target_mass < n):
        raise ValueError("mass must lie strictly between 1 and n")

    centers = X[::stride]
    D = pairwise_distance2(X, centers)
    if np.count_nonzero(D == 0.0) >= len(centers) * target_mass:
        raise ValueError("no positive bandwidth exists for the requested mass")
    h = search_bandwidth(D, target_mass, epanechnikov, lower=np.finfo(float).eps)
    h2 = h * h

    grad: list[np.ndarray] = []
    bias2 = 0.0
    variance = 0.0
    total = 0.0
    for j in range(len(centers)):
        row_d = D[j]
        ix = np.flatnonzero(row_d < h2)
        w_raw = epanechnikov(row_d[ix] / h2)
        N_j = float(w_raw.sum())
        if N_j <= 0.0:
            continue
        w = w_raw / N_j
        Z = X[ix] - w @ X[ix]
        A = Z.T * w
        cov = A @ Z
        smallest = float(np.linalg.eigvalsh(cov)[0])
        if smallest < min_eigen:
            continue
        L = np.linalg.solve(cov, A)
        grad.append(np.sqrt(N_j) * (L @ y[ix]))
        bias2 += (
            N_j * (lipschitz**2) * float(np.dot(w, row_d[ix] ** 2)) / (4.0 * smallest)
        )
        variance += N_j * (sigma**2) * float(np.sum(L * L))
        total += N_j

    if len(grad) < m or total <= 0.0:
        return np.eye(d, m), 1.0
    G_hat = np.asarray(grad, dtype=float).T / np.sqrt(total)
    U, s, _ = np.linalg.svd(G_hat, full_matrices=False)
    eta = np.sqrt(bias2 / total) + np.sqrt(variance / (total * risk))
    radius = min(1.0, eta / (np.sqrt(m) * float(s[m - 1]))) if s[m - 1] > 0.0 else 1.0
    return U[:, :m], float(radius)
