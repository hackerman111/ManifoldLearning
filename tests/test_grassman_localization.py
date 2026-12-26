"""Regression tests for the optional multi-index window expansion."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from ADP import AdaptiveCentersConfig, ADP_Config, ADP_multi_index, ADP_solver
from ADP.engine.common import index_fit
from ADP.solver.grassman import solve


def fit(centers=None):
    rng = np.random.default_rng(42)
    x = rng.standard_normal((300, 7))
    y = np.sin(x[:, 0]) + 0.25 * np.cos(1.5 * x[:, 1])
    cfg = ADP_Config(
        seed=1,
        N_loc=12,
        N_phi=6,
        h_min=0.5,
        N_J=60,
        direction_mode="localized",
        experimental_centers=centers,
    )
    return ADP_multi_index(2, cfg, ADP_solver(solve, max_steps=5)).fit(x, y)


@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan, True])
def test_invalid_threshold(value):
    with pytest.raises(ValueError, match="relax_below_h"):
        AdaptiveCentersConfig(relax_below_h=value)


def test_disabled_and_inactive_threshold_preserve_original_windows():
    base = fit()
    for threshold in (0.0, 0.1):
        model = fit(AdaptiveCentersConfig(relax_below_h=threshold))
        for lhs, rhs in zip(base.trace_, model.trace_, strict=True):
            assert lhs["alpha"] == rhs["alpha"]
            assert "mass_alpha" not in lhs
            assert_allclose(lhs["basis"], rhs["basis"], atol=1e-12)
        assert_allclose(base.basis_, model.basis_, atol=1e-12)


def test_only_weights_use_relaxed_alpha(monkeypatch):
    sampled = []
    original = index_fit.generate_multi_proj

    def record(*args):
        sampled.append(args[-1])
        return original(*args)

    monkeypatch.setattr(index_fit, "generate_multi_proj", record)
    model = fit(AdaptiveCentersConfig(lambda_floor=0.5, relax_below_h=2.0))
    assert len(sampled) >= 3
    assert model.trace_[0]["h"] > 2.0 > model.trace_[-1]["h"]
    for row, raw in zip(model.trace_, sampled, strict=True):
        assert row["mass_alpha"] == raw
        assert row["alpha"] == pytest.approx(raw * min(1.0, row["h"] / 2.0))
        assert row["h_over_factor"] == pytest.approx(row["h"] / row["alpha"])
        assert min(row["experimental_centers"]["localization_eigenvalues"]) >= 0.5
        assert row["mean_mass"] >= 12 - 1e-8
    assert model.trace_[-1]["mean_mass"] > 12.1


def test_initial_window_stays_isotropic_and_sparse_search_agrees():
    dense = fit(AdaptiveCentersConfig(relax_below_h=4))
    sparse = fit(AdaptiveCentersConfig(relax_below_h=4, projection_search=True))
    assert dense.trace_[0]["h"] < 4
    assert dense.trace_[0]["alpha"] == 1
    for lhs, rhs in zip(dense.trace_, sparse.trace_, strict=True):
        assert lhs["mean_mass"] == pytest.approx(rhs["mean_mass"])
        assert lhs["alpha"] == pytest.approx(rhs["alpha"])
        assert_allclose(lhs["basis"], rhs["basis"], atol=1e-9)
