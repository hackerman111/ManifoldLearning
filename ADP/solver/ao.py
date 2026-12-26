"""Exact precomputed-Gram alternating least squares (AO) solver with optional guard.

Implements the exact linear-system alternating optimization from Sections 01, 03,
and 14 of ``ADP.tex`` (including Theorem 5 trajectory guarding via Formula (14)).
"""

from __future__ import annotations

import numpy as np

from ..core.whitened_moments import TrajectoryGuard
from ..engine.common.gaussian_refine import subspace_distance_fast
from .LSMR import HPAOResult, _normalize_index, _validate_inputs


def _profile_loss(
    A: np.ndarray,
    u: np.ndarray,
    w: np.ndarray,
    Q: np.ndarray,
    c: np.ndarray,
) -> float:
    residual = u - np.einsum("jqd,dm,jm->jq", A, Q, c, optimize=True)
    return float(np.sum(w * np.sum(residual * residual, axis=1)))


def solve(
    index_init: np.ndarray,
    U: np.ndarray,
    I: np.ndarray,
    *,
    mass: np.ndarray | None = None,
    lambda_prox: float = 0.05,
    max_steps: int = 5,
    tol: float = 0.0,
    rcond: float = 1e-10,
    rank_tol: float = 1e-10,
    guard: TrajectoryGuard | tuple[np.ndarray, float] | None = None,
) -> HPAOResult:
    """Solve the fixed-window ADP objective via exact normal-equation AO.

    ``U`` has shape ``(J, p, d)``, ``I`` has shape ``(J, p)``, and ``index_init``
    is ``(d,)`` (single-index) or row-basis ``(m, d)`` (multi-index).
    ``mass`` gives the external window weights ``N_j`` (defaults to ones if ``None``).
    When ``guard`` is provided with ``radius < 1``, every inner update is damped
    via Formula (14) so ``D(Q Q^T, ref ref^T) <= radius`` holds at every step.
    """
    index, U_arr, I_arr, mass_arr = _validate_inputs(index_init, U, I, mass)
    if not isinstance(U_arr, np.ndarray):
        raise NotImplementedError("ADP.solver.ao.solve is CPU-only")
    if isinstance(max_steps, bool) or not isinstance(max_steps, (int, np.integer)):
        raise TypeError("max_steps must be an integer")
    max_steps = int(max_steps)
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if not np.isfinite(lambda_prox) or lambda_prox < 0.0:
        raise ValueError("lambda_prox must be finite and nonnegative")
    if not np.isfinite(tol) or tol < 0.0:
        raise ValueError("tol must be finite and nonnegative")
    if not np.isfinite(rcond) or rcond < 0.0:
        raise ValueError("rcond must be finite and nonnegative")
    if not np.isfinite(rank_tol) or rank_tol <= 0.0:
        raise ValueError("rank_tol must be finite and positive")

    single_mode = index.ndim == 1
    index = _normalize_index(index)
    Q = index[:, None].copy() if single_mode else index.T.copy()
    d, m = Q.shape
    J = len(U_arr)
    w = (
        np.ones(J, dtype=float)
        if mass_arr is None
        else np.asarray(mass_arr, dtype=float)
    )

    guard_ref: np.ndarray | None = None
    guard_radius = 1.0
    if guard is not None:
        if isinstance(guard, TrajectoryGuard):
            guard_ref = guard.reference
            guard_radius = guard.radius
        else:
            ref_raw, rad_raw = guard
            tg = TrajectoryGuard(
                reference=np.asarray(ref_raw, dtype=float), radius=float(rad_raw)
            )
            guard_ref = tg.reference
            guard_radius = tg.radius
        if guard_ref.shape != (d, m):
            raise ValueError("guard reference shape must match (d, m)")
        if guard_radius >= 1.0:
            guard_ref = None

    # Precompute per-window Gram matrices once across inner AO steps.
    AT = U_arr.transpose(0, 2, 1)  # (J, d, p)
    G = (AT @ U_arr).reshape(J, d * d)  # (J, d*d)
    b = (AT @ I_arr[..., None])[..., 0]  # (J, d)

    def _refit(Q_cur: np.ndarray) -> np.ndarray:
        Z = U_arr @ Q_cur  # (J, p, m)
        return (np.linalg.pinv(Z, rcond=rcond) @ I_arr[..., None])[..., 0]

    c = _refit(Q)
    initial_loss = _profile_loss(U_arr, I_arr, w, Q, c)
    loss_history = [initial_loss]
    accepted_steps = 0
    guard_damped_steps = 0
    stop_reason = "max_steps"
    last_coefficients = c

    for _ in range(max_steps):
        wc = w[:, None] * c
        H = (wc[:, :, None] * c[:, None, :]).reshape(J, -1).T @ G
        H = H.reshape(m, m, d, d).transpose(0, 2, 1, 3).reshape(m * d, m * d)
        H.flat[:: m * d + 1] += lambda_prox
        rhs = wc.T @ b + lambda_prox * Q.T
        try:
            B = np.linalg.solve(H, rhs.ravel()).reshape(m, d).T
        except np.linalg.LinAlgError:
            stop_reason = "singular_normal_matrix"
            break

        Q0, R = np.linalg.qr(B, mode="reduced")
        if np.linalg.svd(R, compute_uv=False)[-1] < rank_tol:
            stop_reason = "rank_loss"
            break

        if (
            guard_ref is not None
            and subspace_distance_fast(Q0, guard_ref) > guard_radius
        ):
            step = B - Q
            gap = guard_radius - subspace_distance_fast(Q, guard_ref)
            length = float(np.linalg.norm(step))
            if gap <= 0.0 or length == 0.0:
                stop_reason = "guard_boundary"
                break
            t = min(1.0, np.sqrt(m) * gap / (2.0 * length))
            Q0, R = np.linalg.qr(Q + t * step, mode="reduced")
            if (
                np.linalg.svd(R, compute_uv=False)[-1] < rank_tol
                or subspace_distance_fast(Q0, guard_ref) > guard_radius
            ):
                stop_reason = "guard_rejected"
                break
            guard_damped_steps += 1

        step_dist = subspace_distance_fast(Q, Q0)
        Q = Q0
        # c @ R.T gives exact local gradient coordinates R c_j in the Q0 basis
        # so canonical_index's SVD(sqrt(w) * coefficients) matches R (wc^T c) R^T.
        last_coefficients = c @ R.T
        accepted_steps += 1
        c = _refit(Q)
        loss_history.append(_profile_loss(U_arr, I_arr, w, Q, c))
        if tol > 0.0 and step_dist <= tol:
            stop_reason = "tol"
            break

    out_index = Q[:, 0] if single_mode else Q.T
    out_coefficients = last_coefficients[:, 0] if single_mode else last_coefficients
    diagnostics: dict[str, object] = {
        "solver": "ao",
        "accepted_steps": accepted_steps,
        "guard_damped_steps": guard_damped_steps,
        "stop_reason": stop_reason,
        "initial_loss": initial_loss,
        "final_loss": loss_history[-1],
        "loss_history": tuple(loss_history),
    }
    return HPAOResult(
        index=out_index,
        coefficients=out_coefficients,
        diagnostics=diagnostics,
    )
