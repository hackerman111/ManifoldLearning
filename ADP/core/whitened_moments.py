"""Configuration objects for whitened directional moments and Gaussian refinement."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _require_real(name: str, value: object) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise TypeError(f"{name} must be a real number")
    scalar = float(value)
    if not np.isfinite(scalar):
        raise ValueError(f"{name} must be finite")
    return scalar


def _require_int(name: str, value: object, *, minimum: int = 0) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer")
    integer = int(value)
    if integer < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    return integer


@dataclass(frozen=True, slots=True)
class TrajectoryGuard:
    """Reference subspace and certified radius for guarded AO iterations (Theorem 5).

    ``reference`` is an orthonormal ``(d, m)`` basis matrix ``Q_0`` and
    ``radius`` lies in ``[0, 1]``. When ``radius < 1``, initialization starts at
    ``Q_0`` and every inner update stays within ``D(P, Q_0 Q_0^T) <= radius``.
    When ``radius == 1``, the guard is inactive and standard initialization is used.
    """

    reference: np.ndarray = field(compare=False)
    radius: float

    def __post_init__(self) -> None:
        ref = np.array(self.reference, dtype=float, copy=True)
        if ref.ndim != 2 or not (1 <= ref.shape[1] < ref.shape[0]):
            raise ValueError("reference must have shape (d, m) with 1 <= m < d")
        if not np.all(np.isfinite(ref)):
            raise ValueError("reference must contain only finite values")
        if not np.allclose(ref.T @ ref, np.eye(ref.shape[1]), rtol=0.0, atol=1e-10):
            raise ValueError("reference columns must be orthonormal")
        radius = _require_real("radius", self.radius)
        if not 0.0 <= radius <= 1.0:
            raise ValueError("radius must lie in [0, 1]")
        ref.setflags(write=False)
        object.__setattr__(self, "reference", ref)
        object.__setattr__(self, "radius", radius)


@dataclass(frozen=True, slots=True)
class GaussianRefineConfig:
    """Opt-in Hermite derivative averaging post-refinement for ``X ~ N(0, I_d)``.

    Implements Formulas (8)-(10) from ``ADP.tex``. Only valid when covariates are
    i.i.d. standard Gaussian ``N(0, I_d)``.
    """

    degree: int = 5
    orders: tuple[int, ...] = (2, 2, 4, 4)
    extra_columns: bool = True
    kappa: float | None = None
    rtol: float = 1e-12
    seed: int | None = None

    def __post_init__(self) -> None:
        degree = _require_int("degree", self.degree, minimum=1)
        object.__setattr__(self, "degree", degree)
        if not isinstance(self.orders, tuple) or not self.orders:
            raise ValueError("orders must be a non-empty tuple of integers")
        cleaned_orders = []
        for order in self.orders:
            order_int = _require_int("orders entry", order, minimum=0)
            if order_int >= degree:
                raise ValueError("each order must be strictly less than degree")
            cleaned_orders.append(order_int)
        object.__setattr__(self, "orders", tuple(cleaned_orders))
        if not isinstance(self.extra_columns, (bool, np.bool_)):
            raise TypeError("extra_columns must be boolean")
        object.__setattr__(self, "extra_columns", bool(self.extra_columns))
        if self.kappa is not None:
            kappa = _require_real("kappa", self.kappa)
            if kappa <= 0.0:
                raise ValueError("kappa must be positive")
            object.__setattr__(self, "kappa", kappa)
        rtol = _require_real("rtol", self.rtol)
        if not 0.0 <= rtol < 1.0:
            raise ValueError("rtol must lie in [0, 1)")
        object.__setattr__(self, "rtol", rtol)
        if self.seed is not None:
            seed = _require_int("seed", self.seed, minimum=0)
            object.__setattr__(self, "seed", seed)


@dataclass(frozen=True, slots=True)
class WhitenedMomentsConfig:
    """Opt-in noise-corrected (whitened) directional moments and flat localization.

    Replaces ``(I_j, U_j)`` with thin-SVD whitened moments from
    ``L_j = Phi_j (X - 1 M_j^T)^T diag(a_j) = W_j D_j V_j^T`` (Formula (1)) and
    sets localization spectrum ``Lambda_{bb} = (s_b / s_1)^spectrum_beta``
    (default ``spectrum_beta=0.0``, i.e. ``Lambda = I_m``).
    """

    scale: str = "unit"
    spectrum_beta: float = 0.0
    rank_rtol: float = 1e-10
    skip_directions_when_full: bool = True
    alpha_floor: float = 0.0
    guard: TrajectoryGuard | None = None
    gaussian_refine: GaussianRefineConfig | None = None

    def __post_init__(self) -> None:
        if self.scale not in {"unit", "mass"}:
            raise ValueError("scale must be 'unit' or 'mass'")
        spectrum_beta = _require_real("spectrum_beta", self.spectrum_beta)
        if spectrum_beta < 0.0:
            raise ValueError("spectrum_beta must be nonnegative")
        object.__setattr__(self, "spectrum_beta", spectrum_beta)

        rank_rtol = _require_real("rank_rtol", self.rank_rtol)
        if not 0.0 < rank_rtol < 1.0:
            raise ValueError("rank_rtol must lie strictly in (0, 1)")
        object.__setattr__(self, "rank_rtol", rank_rtol)

        if not isinstance(self.skip_directions_when_full, (bool, np.bool_)):
            raise TypeError("skip_directions_when_full must be boolean")
        object.__setattr__(
            self, "skip_directions_when_full", bool(self.skip_directions_when_full)
        )

        alpha_floor = _require_real("alpha_floor", self.alpha_floor)
        if not 0.0 <= alpha_floor <= 1.0:
            raise ValueError("alpha_floor must lie in [0, 1]")
        object.__setattr__(self, "alpha_floor", alpha_floor)

        if self.guard is not None:
            if not isinstance(self.guard, TrajectoryGuard):
                raise TypeError("guard must be TrajectoryGuard")
            if self.guard.radius < 1.0 and spectrum_beta != 0.0:
                raise ValueError("active trajectory guard requires spectrum_beta=0.0")

        if self.gaussian_refine is not None and not isinstance(
            self.gaussian_refine, GaussianRefineConfig
        ):
            raise TypeError("gaussian_refine must be GaussianRefineConfig")
