"""Deterministic mathematical checks and replay against archived numerical fits."""

import json

from audit import information, spectrum
from harmonic import _loss_gradient, fit_harmonics, refit
from multiscale import design_points, estimate
from recover import recover
from residual import inputs, rescue
from run_osc import CFG, OUT, np, sample, target
from run_scales import dataset, path


def check_gradient():
    rng = np.random.default_rng(91)
    x, y = rng.normal(size=(125, 6)), rng.normal(size=125)
    waves = rng.normal(size=(6, 3))
    _, gradient = _loss_gradient(x, y, waves)
    numerical = np.zeros_like(gradient)
    h = 1e-6
    for i in np.ndindex(gradient.shape):
        step = np.zeros_like(waves)
        step[i] = h
        fwd = _loss_gradient(x, y, waves + step)[0]
        bwd = _loss_gradient(x, y, waves - step)[0]
        numerical[i] = (fwd - bwd) / (2 * h)
    np.testing.assert_allclose(gradient, numerical, rtol=1e-6, atol=4e-8)


def check_phase():
    rng = np.random.default_rng(62)
    x = rng.normal(size=(500, 7))
    w = np.linalg.qr(rng.normal(size=(7, 3)))[0]
    v = x @ w
    y = np.sin(v + 0.7).sum(axis=1) - 0.2 * np.cos(v[:, 1])
    fit, winner, statuses = fit_harmonics(x, y, w)
    assert fit.mse < 1e-20 and winner == "direct" and statuses == [0]
    offset = rng.normal(size=7)
    a = refit(x, y, w * 1.1)
    b = refit(x + offset, y, w * 1.1)
    np.testing.assert_allclose(a.waves, b.waves, atol=1e-9, rtol=0)
    assert max(a.mse, b.mse) < 1e-10
    waves = spectrum(np.eye(7)[:, :3], 8)
    np.testing.assert_allclose(information(np.eye(7)[:, :3], waves), (1, 1))
    np.testing.assert_allclose(
        information(np.eye(7)[:, 3:6], waves), (0, np.exp(-72)), atol=0
    )


def check_design():
    rng = np.random.default_rng(19)
    z = rng.normal(size=(CFG["n"], CFG["d"]))
    anchor = rng.normal(size=z.shape[1])
    old = z.copy()
    x = design_points(z, anchor)
    np.testing.assert_array_equal(z, old)
    np.testing.assert_array_equal(x[700:], z[700:])
    for sub, s in ((slice(350), 0.15), (slice(350, 700), 0.33)):
        np.testing.assert_allclose(x[sub], s * z[sub] + np.sqrt(1 - s * s) * anchor)


def check_residual():
    x, y, _ = inputs("single", 262005)
    data = json.loads((OUT / "raw/single/8-262005.json").read_text())
    base = np.array(data["fits"]["pool"]["basis"])
    corrected, errors = rescue(x, y, base)
    assert errors[1] < errors[0]
    np.testing.assert_allclose(corrected.T @ corrected, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(errors, [0.2282090926, 0.1151532336], atol=1e-9, rtol=0)


def check_replays():
    def compare(b, saved):
        q = np.array(saved["basis"])
        np.testing.assert_allclose(b @ b.T, q @ q.T, rtol=0, atol=1e-10)

    for scheme, a, seed, arm in (
        ("independent", 2, 261602, "harmonic"),
        ("clustered", 8, 261618, "staged"),
    ):
        x, y, _ = sample(scheme, a, seed)
        result, _ = recover(x, y, seed=seed, clustered=scheme == "clustered")
        raw = json.loads(target((scheme, a, seed, "python"), "test").read_text())
        compare(result.basis, raw["fits"][arm])
    for seed in (261800, 261817):
        x, y, _ = dataset(8, seed)
        first, full, _ = estimate(x, y, seed=seed)
        raw = json.loads(path(8, seed).read_text())
        compare(first.basis, raw["fits"]["path"])
        compare(full.basis, raw["fits"]["search"])


if __name__ == "__main__":
    for check in (
        check_gradient,
        check_phase,
        check_design,
        check_residual,
        check_replays,
    ):
        check()
        print(check.__name__, "OK", flush=True)
