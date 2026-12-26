"""Configuration for orthogonal mixture control-variate debiasing in ADP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, slots=True)
class ControlVariateConfig:
    """Opt-in parameters for orthogonal mixture control-variate debiasing.

    Fits a cross-fitted low-dimensional polynomial + Gaussian RBF mixture
    ``g_hat(Y_k^T X)`` at outer iteration ``k >= min_step``, removes its local
    linear part inside each kernel neighborhood to obtain the orthogonal
    nonlinear residual ``R_{2,j}^perp``, and forms

        I_j^{cv} = I_j(Y) - eta * (I_j(g_hat) - U_j Y_k c_{j,g})

    preserving the exact first-derivative ``ADP_Grassmann`` objective and
    local mean ``S_j``.
    """

    n_centers: int = 40
    n_folds: int = 5
    ridge_grid: tuple[float, ...] = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
    bandwidth_scale: float = 1.0
    local_ridge: float = 1e-6
    eta_mode: str = "auto"
    eta: float = 1.0
    min_step: int = 0
    degree_poly: int = 2

    def __post_init__(self) -> None:
        for name in ("n_centers", "n_folds", "min_step", "degree_poly"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(f"{name} must be an integer")
        if self.n_centers < 0:
            raise ValueError("n_centers must be nonnegative")
        if self.n_folds < 1:
            raise ValueError("n_folds must be at least 1")
        if self.min_step < 0:
            raise ValueError("min_step must be nonnegative")
        if self.degree_poly not in (1, 2):
            raise ValueError("degree_poly must be 1 or 2")
        if not self.ridge_grid:
            raise ValueError("ridge_grid must be non-empty")
        for lam in self.ridge_grid:
            if not np.isfinite(lam) or lam <= 0.0:
                raise ValueError("ridge_grid entries must be finite and positive")
        if not np.isfinite(self.bandwidth_scale) or self.bandwidth_scale <= 0.0:
            raise ValueError("bandwidth_scale must be finite and positive")
        if not np.isfinite(self.local_ridge) or self.local_ridge < 0.0:
            raise ValueError("local_ridge must be finite and nonnegative")
        if self.eta_mode not in {"auto", "fixed"}:
            raise ValueError("eta_mode must be 'auto' or 'fixed'")
        if not np.isfinite(self.eta) or not (0.0 <= self.eta <= 1.0):
            raise ValueError("eta must lie in [0, 1]")
