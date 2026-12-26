"""F2. Gaussian radial weights with the same target mass and bandwidth schedule."""

from dataclasses import replace

import numpy as np

from ADP import ADP_multi_index


def gaussian(squared_distance):
    return np.exp(-12.5 * squared_distance)


def fit(x, y, config, solver, m=3):
    return ADP_multi_index(m, replace(config, kernel=gaussian), solver).fit(x, y)
