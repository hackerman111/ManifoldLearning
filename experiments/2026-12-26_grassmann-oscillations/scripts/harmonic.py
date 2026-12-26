"""Experimental harmonic regression after an ADP Grassmann pilot.

The number of waves equals the pilot rank. Only X, y and a pilot are observed.
A localized pilot requires measurements made at the corresponding design points.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass
class Fit:
    waves: np.ndarray
    coefficients: np.ndarray
    mse: float
    status: int
    iterations: int

    @property
    def basis(self):
        if np.linalg.matrix_rank(self.waves) != self.waves.shape[1]:
            raise ValueError("Degenerate harmonic fit")
        return np.linalg.qr(self.waves)[0]


def _profile(x, y, waves):
    angle = x @ waves
    design = np.column_stack((np.ones(len(y)), np.sin(angle), np.cos(angle)))
    coeff = np.linalg.lstsq(design, y, rcond=None)[0]
    return design @ coeff - y, design, coeff


def _loss_gradient(x, y, waves):
    residual, design, coeff = _profile(x, y, waves)
    m = waves.shape[1]
    slope = (
        design[:, m + 1 :] * coeff[1 : m + 1] - design[:, 1 : m + 1] * coeff[m + 1 :]
    )
    return 0.5 * (residual @ residual), x.T @ (residual[:, None] * slope)


def refit(x, y, initial):
    """Refit all frequencies jointly, profiling out the linear coefficients."""

    def value(flat):
        objective, grad = _loss_gradient(x, y, flat.reshape(initial.shape))
        return objective, grad.ravel()

    opt = minimize(
        value,
        initial.ravel(),
        method="L-BFGS-B",
        jac=True,
        options={"ftol": 1e-10, "maxiter": 250},
    )
    waves = opt.x.reshape(initial.shape)
    residual, _, coeff = _profile(x, y, waves)
    return Fit(waves, coeff, float(np.mean(residual**2)), opt.status, opt.nit)


def _search(x, residual, pilot, rng, starts, odd):
    """Search the residual periodogram, including directions outside the pilot."""
    d, m = pilot.shape
    v = rng.normal(size=(d, starts))
    v[:, : starts // 5] = pilot @ rng.normal(size=(m, starts // 5))
    radii = rng.uniform(0.4, 2.4, starts)
    radii[-starts // 8 :] = rng.uniform(3.0, 16.0, starts // 8)
    v *= radii / np.linalg.norm(v, axis=0)
    # Only the batched proposal search uses float32. All joint refits use float64.
    z, r, v = (a.astype(np.float32) for a in (x, residual, v))
    best = -1.0
    for step in range(16):
        phase = z @ v
        sin, cos = np.sin(phase), np.cos(phase)
        a = r @ sin
        b = 0 if odd else r @ cos
        scores = a**2 + b**2
        k = np.argmax(scores)
        if scores[k] > best:
            best, candidate = scores[k], v[:, k].copy()
        grad = z.T @ (r[:, None] * (a * cos - b * sin))
        grad /= np.maximum(np.linalg.norm(grad, axis=0), 1e-8)
        v += (0.4 * (1 - step / 16) + 0.03) * grad
    return candidate.astype(float)


def fit_harmonics(x, y, pilot, *, seed=1):
    """Return best fit, initialization label and all attempted solver statuses."""
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or pilot.ndim != 2
        or len(pilot) != x.shape[1]
    ):
        raise ValueError("Expected X (n,d), y (n,), pilot (d,m)")
    if np.var(y) == 0:
        raise ValueError("Constant responses do not identify a subspace")
    best = refit(x, y, pilot)
    winner = "direct"
    statuses = [best.status]
    rng = np.random.default_rng(seed)
    for name, starts, odd in (("general", 512, False), ("odd_start", 1024, True)):
        if best.mse <= 0.12 * np.var(y):
            break
        waves = np.empty((x.shape[1], 0))
        for _ in range(pilot.shape[1]):
            r = -_profile(x, y, waves)[0]
            w = _search(x, r, pilot, rng, starts, odd)
            candidate = refit(x, y, np.column_stack((waves, w)))
            statuses.append(candidate.status)
            waves = candidate.waves
        if candidate.mse < best.mse:
            best, winner = candidate, name
    return best, winner, statuses


def clustered_points(independent, anchor, count, scale):
    """Design points before acquiring y. Transform only the first count rows."""
    if not (0 < scale < 1 and 0 < count < len(independent)):
        raise ValueError("Invalid pilot scale or size")
    x = np.array(independent, dtype=float, copy=True)
    x[:count] = np.sqrt(1.0 - scale**2) * anchor + scale * x[:count]
    return x
