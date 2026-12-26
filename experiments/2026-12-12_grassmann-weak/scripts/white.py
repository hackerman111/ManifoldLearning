"""Ablation. Keep every randomly drawn direction, whiten only."""

from unittest.mock import patch

from p1 import whiten

from ADP import ADP_multi_index, calculate_statistics
from ADP.engine.common import index_fit


def fit(x, y, config, solver, m=3):
    def statistics(x, y, blocks, directions, **kwargs):
        raw = directions.copy()
        xc = x - x.mean(axis=0)
        blocks = list(blocks)
        for start, w in blocks:
            batch = slice(start, start + len(w))
            raw[batch] = whiten(xc, w / w.sum(axis=1, keepdims=True), raw[batch])
        return calculate_statistics(x, y, iter(blocks), raw, **kwargs)

    with patch.object(index_fit, "calculate_statistics", statistics):
        return ADP_multi_index(m, config, solver).fit(x, y)
