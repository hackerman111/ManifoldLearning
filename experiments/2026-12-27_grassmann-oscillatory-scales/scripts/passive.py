"""Spectral candidate for existing Gaussian inputs. No query interface."""

import numpy as np
from common import _evaluate_hermites, _hermite_indices, refine
from scipy.spatial.distance import cdist


def integrated_score(x, y, s):
    """Gaussian integral of the empirical complex moments, real symmetric form."""
    kernel = np.exp(-0.5 * s * cdist(x, x, "sqeuclidean"))
    a = (y - y.mean()) / len(y)
    weights = kernel * a[:, None] * a[None, :]
    rows = weights.sum(axis=1)
    factor = 2 * s * (1 + s)
    mat = x.T @ ((1 + factor) * (weights @ x) - factor * rows[:, None] * x)
    return (mat + mat.T) / 2 + s * rows.sum() * np.eye(x.shape[1])


def predict(train, y, test, q):
    """Use exactly the previous cubic + radial fit on training observations."""
    mean = train.mean(0)
    scale = np.sqrt(train.var(0).mean())
    z = ((train - mean) / scale) @ q
    test_z = ((test - mean) / scale) @ q
    powers, _ = _hermite_indices(q.shape[1], 3)
    centers = z[:64]

    def design(v):
        poly = _evaluate_hermites(v, powers, 3)
        kernel = np.exp(-0.5 * cdist(v, centers, "sqeuclidean"))
        return np.column_stack((poly, kernel))

    reg = np.column_stack(
        (np.zeros((len(centers), len(powers))), np.sqrt(0.5) * np.eye(len(centers)))
    )
    c = np.linalg.lstsq(
        np.vstack((design(z), reg)), np.r_[y, np.zeros(len(centers))], rcond=None
    )[0]
    return design(test_z) @ c


def candidate(x, y, scale, m):
    moment = integrated_score(x, y, scale)
    q = np.linalg.eigh(moment)[1][:, -m:]
    return refine(x, y, refine(x, y, q))


def estimate(x, y, pooled, *, seed=1):
    """Use the original pooled result if no transformation predicts on held-out rows."""
    x, y, pooled = map(np.asarray, (x, y, pooled))
    if (
        x.ndim != 2
        or y.shape != (len(x),)
        or pooled.ndim != 2
        or x.shape[1] != len(pooled)
    ):
        raise ValueError("Check input shapes X, y and pooled basis")
    if len(y) < 80 or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Expected at least 80 finite observations")
    d, m = pooled.shape
    idx = np.random.default_rng(seed).permutation(len(y))
    train, test = np.split(idx, [3 * len(y) // 4])
    if not y[train].std() > 0:
        raise ValueError("Constant training responses")
    std = (y - y[train].mean()) / y[train].std()
    channels = {
        "raw": std,
        "abs": np.abs(std),
        "power": std**2,
        "cos": np.cos(1.4 * std),
    }
    scores = {}
    best = None
    for name, target in channels.items():
        t = target[train]
        null = np.mean((target[test] - t.mean()) ** 2)
        if null <= 1.0e-14 or t.var() <= 1.0e-14:
            continue
        for width in (0.25, 2.0):
            q = candidate(x[train], t, width / d, m)
            pred = predict(x[train], t, x[test], q)
            gain = float(1 - np.mean((pred - target[test]) ** 2) / null)
            scores[f"{name}/{width}"] = gain
            if best is None or gain > best[0]:
                best = (gain, name, width)
    if best is None or best[0] < 0.05:
        return pooled, {"winner": "fallback", "scores": scores}
    _, name, width = best
    return candidate(x, channels[name], width / d, m), {
        "winner": f"{name}/{width}",
        "scores": scores,
    }
