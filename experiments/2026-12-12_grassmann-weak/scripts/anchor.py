"""Ablation. Keep the first m sketch rows aligned with the current basis only."""

from unittest.mock import patch

from ADP import ADP_multi_index, calculate_multi_weight, calculate_statistics
from ADP.engine.common import index_fit


def fit(x, y, config, solver, m=3):
    basis = None

    def weights(x, centers, current, *args, **kwargs):
        nonlocal basis
        basis = current
        return calculate_multi_weight(x, centers, current, *args, **kwargs)

    def statistics(x, y, blocks, directions, **kwargs):
        raw = directions.copy()
        raw[:, : basis.shape[1]] = basis.T
        return calculate_statistics(x, y, blocks, raw, **kwargs)

    with (
        patch.object(index_fit, "calculate_multi_weight", weights),
        patch.object(index_fit, "calculate_statistics", statistics),
    ):
        return ADP_multi_index(m, config, solver).fit(x, y)
