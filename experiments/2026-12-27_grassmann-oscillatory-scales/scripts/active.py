"""Choose points before observing their responses. Budget 100+36*d calls."""

import numpy as np
from common import _evaluate_hermites, _hermite_indices, solve


def choose_radius(t, y):
    """Fit one scale to a variogram along independent Gaussian arcs."""
    i, j = np.triu_indices(len(t), 1)
    lag = t[j] - t[i]
    diff = np.mean((y[:, j] - y[:, i]) ** 2, axis=0) / 2
    freqs = np.geomspace(0.9, 300, 120)
    shape = 1 - np.cos(lag)[None, :] ** (freqs[:, None] ** 2)
    amplitude = 0.4 * np.median(diff[lag > 0.25]) + 0.6 * y.var()
    if amplitude <= 0:
        raise ValueError("Constant calibration responses")
    floor = np.clip(np.mean(diff[lag < 0.012]), 0.03 * amplitude, 0.15 * amplitude)
    residual = ((diff - floor) / amplitude - (1 - floor / amplitude) * shape) / (
        0.2 + shape
    )
    loss = np.log1p(2 * residual**2).mean(axis=1)
    return float(0.78 / freqs[np.argmin(loss)])


def local_fit(z, y):
    """One ridge cubic per center. Compute the derivative in projected coordinates."""
    count, n, m = z.shape
    p, raised = _hermite_indices(m, 3)
    design = _evaluate_hermites(z.reshape(-1, m), p, 3).reshape(count, n, -1)
    penalty = np.array([0.0, 2.0, 6.0, 16.0])[p.sum(1)]
    dt = design.transpose(0, 2, 1)
    c = np.linalg.solve(dt @ design + np.diag(penalty), dt @ y[..., None])[..., 0]
    grad = design[:, :, : len(raised)] @ (np.sqrt(p[: len(raised)] + 1) * c[:, raised])
    return y - (design @ c[..., None])[..., 0], grad


def correct(x, y, basis):
    """Ten damped tangent corrections on the accumulated local coordinates."""
    d, m = basis.shape
    flat = x.reshape(-1, d)
    q = basis.copy()
    for _ in range(10):
        residual, grad = local_fit(x @ q, y)
        v = flat - (flat @ q) @ q.T
        jac = (v[:, :, None] * grad.reshape(-1, 1, m)).reshape(len(flat), d * m)
        delta = np.linalg.solve(
            jac.T @ jac + 10 * np.eye(d * m), jac.T @ residual.ravel()
        ).reshape(d, m)
        q = np.linalg.qr(q + 0.85 * (delta - q @ (q.T @ delta)))[0]
    r, _ = local_fit(x @ q, y)
    return q, float(np.mean(r**2))


def estimate(measure, *, d=25, m=3, seed=1, mode="adaptive"):
    """Request four batches. Return a basis and the complete trajectory.

    measure(points) must supply one real response per row, in input order.
    Controls reuse random streams, never responses measured at different points.
    """
    if not 1 <= m < d or m > 6 or mode not in ("adaptive", "isotropic", "fixed"):
        raise ValueError("Expected 1 <= m < d, m <= 6 and a supported acquisition mode")

    def query(points):
        y = np.asarray(measure(points.reshape(-1, d)), dtype=float)
        if y.shape != (points.size // d,) or not np.isfinite(y).all():
            raise ValueError("Expected finite one-dimensional responses")
        return y.reshape(points.shape[:-1])

    rng = np.random.default_rng(seed)
    t = np.r_[0.0, np.geomspace(0.008, 1.35, 9)]
    u, v = rng.normal(size=(2, 10, 1, d))
    pilot = query(u * np.cos(t)[None, :, None] + v * np.sin(t)[None, :, None])
    s = 0.14 if mode == "fixed" else choose_radius(t, pilot)
    centers = rng.normal(size=(6, 1, d)) * np.sqrt(1.0 - s**2)
    xs, ys, operators, moments, trace = [], [], [], [], []
    q = None
    for stretch in (1.0, 2.2, 6.0):
        rotation, r = np.linalg.qr(rng.normal(size=(6, d, d)))
        rotation *= np.where(np.diagonal(r, axis1=1, axis2=2) < 0, -1.0, 1.0)[
            :, None, :
        ]
        frame = np.sqrt(d) * np.concatenate((rotation, -rotation), axis=1)
        transform = np.eye(d)
        if q is not None and mode != "isotropic":
            transform = stretch * np.eye(d) + (0.85 - stretch) * (q @ q.T)
        x = frame @ transform
        y = query(centers + s * x)
        y = y - y.mean(axis=1, keepdims=True)
        xs.append(x)
        ys.append(y)
        operators.append(np.broadcast_to(transform, (6, d, d)))
        moments.append((frame.transpose(0, 2, 1) @ y[..., None])[..., 0] / (2 * d))
        previous = q
        if q is None:
            q = np.linalg.svd(moments[0], full_matrices=False)[2][:m].T
        rhs = np.concatenate(moments)
        step = solve(
            q.T, np.concatenate(operators), rhs, mass=np.ones(len(rhs)), max_steps=20
        )
        starts = {"grass": step.index.T}
        z = np.concatenate(xs, axis=1)
        responses = np.concatenate(ys, axis=1)
        if previous is not None:
            starts["previous"] = previous
            zt = z.transpose(0, 2, 1)
            slopes = np.linalg.solve(zt @ z, zt @ responses[..., None])[..., 0]
            starts["slopes"] = np.linalg.svd(slopes, full_matrices=False)[2][:m].T
        fits = {name: correct(z, responses, b) for name, b in starts.items()}
        selected = min(fits, key=lambda name: fits[name][1])
        q = fits[selected][0]
        trace.append(
            {
                "basis": q.tolist(),
                "initial": step.index.T.tolist(),
                "stop": step.diagnostics["stop_reason"],
                "selected": selected,
                "losses": {name: f[1] for name, f in fits.items()},
            }
        )
    return q, {"radius": s, "trace": trace, "measurements": 100 + 36 * d}
