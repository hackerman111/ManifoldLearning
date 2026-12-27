"""Independent identities and end-to-end reruns on archived outputs."""

import json

from bench import (
    CFG,
    acquire,
    active,
    data_hash,
    dataset,
    method_seed,
    np,
    passive,
    path,
)
from common import _evaluate_hermites, _hermite_indices


def moment():
    rng = np.random.default_rng(42)
    x, y = rng.normal(size=(11, 2)), rng.normal(size=11)
    u, weights = np.polynomial.hermite.hermgauss(36)
    nodes = np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)
    mass = np.outer(weights, weights).ravel() / np.pi
    for s in (0.01, 0.08, 0.42):
        t = np.sqrt(2 * s) * nodes
        a = np.exp(1j * t @ x.T) * (y - y.mean()) / len(y)
        m = a @ x - 1j * t * a.sum(axis=1, keepdims=True)
        integral = (m.T @ (m.conj() * mass[:, None])).real
        np.testing.assert_allclose(
            passive.integrated_score(x, y, s), integral, rtol=0, atol=2.0e-13
        )
    for s in (0.01, 0.08):
        w2 = np.array([144.0, 164.0])
        norm = np.sqrt(
            w2 / (2 * (1 + 2 * s) ** 12.5) * (np.exp(-w2 / (1 + 2 * s)) + np.exp(-w2))
        )
        noise = CFG["noise"] * np.sqrt(CFG["d"] * (1 + s) / CFG["n"])
        print("s, raw signal norm bound, noise RMS", s, norm.sum(), noise)


def gradient():
    rng = np.random.default_rng(137)
    z, y = rng.normal(size=(2, 60, 3)), rng.normal(size=(2, 60))
    residual, grad = active.local_fit(z, y)
    p, _ = _hermite_indices(3, 3)
    reg = np.diag(np.sqrt(np.array([0.0, 2.0, 6.0, 16.0])[p.sum(1)]))
    for j in range(len(y)):
        design = _evaluate_hermites(z[j], p, 3)
        beta = np.linalg.lstsq(
            np.vstack([design, reg]), np.r_[y[j], np.zeros(len(p))], rcond=None
        )[0]
        np.testing.assert_allclose(
            y[j] - design @ beta, residual[j], rtol=0, atol=2.0e-13
        )
        for k, delta in enumerate(np.eye(3) * 1.0e-5):
            plus = _evaluate_hermites(z[j] + delta, p, 3)
            minus = _evaluate_hermites(z[j] - delta, p, 3)
            np.testing.assert_allclose(
                (plus - minus) @ beta / 2.0e-5, grad[j, :, k], rtol=0, atol=2.0e-9
            )


def rerun(family):
    seed = CFG["first_seed"]
    ms = method_seed(seed)
    x, y, b, response, eps = dataset(family, seed)
    record = json.loads(path((family, seed, "passive")).read_text())
    pooled = np.array(record["fits"]["pool"]["basis"])
    q, info = passive.estimate(x, y, pooled, seed=ms)
    saved = record["fits"]["spectral"]
    assert info["winner"] == record["meta"]["spectral"]["winner"]
    assert saved["sha256"] == data_hash(x, y, b)
    np.testing.assert_allclose(q, saved["basis"], atol=1.0e-12, rtol=0)
    print("Replayed passive and all three acquisition modes", family, info["winner"])
    record = json.loads(path((family, seed, "active")).read_text())
    for arm in ("fixed", "isotropic", "adaptive"):
        pts, labels, q, info = acquire(response, eps, ms, arm)
        saved = record["fits"][arm]
        assert saved["sha256"] == data_hash(pts, labels, b)
        assert info == record["meta"][arm]
        np.testing.assert_allclose(q, saved["basis"], atol=1.0e-12, rtol=0)


if __name__ == "__main__":
    moment()
    gradient()
    for family in ("original8", "switch", "mixed", "warped"):
        rerun(family)
    print("All checks passed")
