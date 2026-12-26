"""Experimental, response-based correction of fitted Grassmann bases."""

import numpy as np
from scipy.spatial.distance import cdist

from ADP.engine.common.gaussian_refine import _evaluate_hermites, _hermite_indices


def _standardize(x):
    return (x - x.mean(axis=0)) / np.sqrt(x.var(axis=0).mean())


def _fit_link(z, y):
    powers, raised = _hermite_indices(z.shape[1], 3)
    centers = z[:64]
    poly = _evaluate_hermites(z, powers, 3)
    kernel = np.exp(-0.5 * cdist(z, centers, metric="sqeuclidean"))
    design = np.column_stack((poly, kernel))
    penalty = np.zeros((len(centers), design.shape[1]))
    penalty[:, len(powers) :] = np.sqrt(0.5) * np.eye(len(centers))
    c = np.linalg.lstsq(
        np.vstack((design, penalty)), np.r_[y, np.zeros(len(centers))], rcond=None
    )[0]
    radial = c[len(powers) :]
    residual = y - design @ c
    g = poly[:, : len(raised)] @ (np.sqrt(powers[: len(raised)] + 1) * c[raised])
    g += kernel @ (radial[:, None] * centers) - (kernel @ radial)[:, None] * z
    return residual, g


def refine(x, y, basis):
    """Four tangent updates using one regression shared across all centers."""
    x = _standardize(x)
    q = basis
    for _ in range(4):
        residual, g = _fit_link(x @ q, y)
        delta = x.T @ (residual[:, None] * g) @ np.linalg.pinv(g.T @ g)
        q = np.linalg.qr(q + (delta - q @ (q.T @ delta)))[0]
    return q


def select_basis(x, y, bases, *, correct=True):
    """Score each pilot on the same training responses. Return basis and MSEs."""
    scaled = _standardize(x)
    scores = []
    candidates = []
    for basis in bases:
        q = refine(x, y, basis) if correct else basis
        residual, _ = _fit_link(scaled @ q, y)
        scores.append(float(np.mean(residual**2)))
        candidates.append(q)
    return candidates[np.argmin(scores)], scores
