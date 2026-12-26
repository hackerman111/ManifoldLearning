import numpy as np

from ADP import ADP_multi_index, ADP_solver


def transform(U, I):
    values, vectors = np.linalg.eigh(U @ U.swapaxes(1, 2))
    floor = np.sqrt(np.finfo(float).eps) * values[:, -1:]
    scale = np.where(floor > 0, np.maximum(values, floor), 1.0) ** (-0.25)
    W = scale[:, :, None] * vectors.swapaxes(1, 2)
    return W @ U, (W @ I[:, :, None]).squeeze(-1)


def fit(x, y, config, solver, m=3):
    def solve(index, U, I, **kwargs):
        return solver.method(index, *transform(U, I), **kwargs)

    return ADP_multi_index(m, config, ADP_solver(solve, **solver.settings)).fit(x, y)
