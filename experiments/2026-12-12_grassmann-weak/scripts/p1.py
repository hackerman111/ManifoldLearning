"""Grassmann ADP with a noise-orthogonal sketch containing the current basis."""

from unittest.mock import patch

import numpy as np

from ADP import ADP_multi_index, calculate_multi_weight, calculate_statistics
from ADP.engine.common import index_fit


def whiten(x, a, raw):
    q = (raw @ x.T - raw @ (a @ x)[..., None]) * a[:, None, :]
    eig, vec = np.linalg.eigh(q @ q.swapaxes(1, 2))
    radius = np.sqrt((a * a).sum(axis=1, keepdims=True))
    scale = np.divide(
        radius,
        np.sqrt(np.maximum(eig, 0)),
        out=np.zeros_like(eig),
        where=eig > 1e-8 * eig[:, -1:],
    )
    return scale[..., None] * (vec.swapaxes(1, 2) @ raw)


def fit(x, y, config, solver, m=3):
    basis = None

    def weights(x, centers, current, *args, **kwargs):
        nonlocal basis
        basis = current
        return calculate_multi_weight(x, centers, current, *args, **kwargs)

    def statistics(x, y, blocks, directions, **kwargs):
        raw = directions.copy()
        raw[:, : basis.shape[1]] = basis.T
        xc = x - x.mean(axis=0)
        blocks = list(blocks)
        for start, w in blocks:
            batch = slice(start, start + len(w))
            raw[batch] = whiten(xc, w / w.sum(axis=1, keepdims=True), raw[batch])
        return calculate_statistics(x, y, iter(blocks), raw, **kwargs)

    with (
        patch.object(index_fit, "calculate_multi_weight", weights),
        patch.object(index_fit, "calculate_statistics", statistics),
    ):
        return ADP_multi_index(m, config, solver).fit(x, y)
