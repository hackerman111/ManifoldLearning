"""Check finite geometric factors using the observation-level local WLS row."""
from itertools import product
import numpy as np


def path(factor, orders):
    q = np.array([3.0, np.sqrt(3.0)]) / 8
    t0, s0 = 0.1, 0.004
    end = factor**2 * t0
    u = q * np.asarray(orders) / (32 * end)
    v = (q - t0 * u) / s0
    b = min(q) / (128 * end)
    y2 = b * np.array([4.0, 1.0])
    magnitudes = np.sqrt(np.column_stack([u - y2 / 2, y2, v]))
    signs = np.array(list(product([-1.0, 1.0], repeat=3)) * 2)
    x = np.vstack([np.zeros(3), signs * magnitudes[0], signs * magnitudes[1]])
    f = x[:, 0]**2 / 2 + x[:, 1]
    info = []
    for t in np.linspace(t0, end, 21):
        lo, hi = 7 * s0 / 8, s0
        for _ in range(64):
            s = (lo + hi) / 2
            if np.sum((t*u + s*v)**2) > 3/16:
                hi = s
            else:
                lo = s
        weights = np.maximum(0, 1 - (t*(x[:, 0]**2 + x[:, 1]**2 / 2) + s*x[:, 2]**2)**2)
        assert abs(weights.sum() - 30) < 1e-12
        weights /= weights.sum()
        z = x[:, :2] - weights @ x[:, :2]
        rhs = z.T * weights
        rows = [np.linalg.solve(rhs @ z + ridge * np.eye(2), rhs)[1] for ridge in (0, 0.4)]
        values = [(p @ f)**2 / (p @ p) for p in rows]
        np.testing.assert_allclose(values[0], values[1], rtol=1e-12)
        info.append(values[0])
    return np.array(info)


if __name__ == "__main__":
    for a in (1.01, np.sqrt(2), 2, 10):
        up, down = (path(a, order) for order in ((1, 2), (2, 1)))
        np.testing.assert_allclose(up[0], down[0], rtol=1e-12)
        assert np.all(np.diff(up) > 0) and np.all(np.diff(down) < 0)
        print(f"a={a:.6g} initial={up[0]:.10g} up={up[-1]:.10g} down={down[-1]:.10g}")
