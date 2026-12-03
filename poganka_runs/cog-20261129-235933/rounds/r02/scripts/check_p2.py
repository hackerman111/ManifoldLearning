from math import exp, sqrt
from numpy import cos, sin
from numpy.polynomial.hermite import hermgauss
import numpy as np
from scipy.special import ndtr, roots_genlaguerre
from scipy.stats import t

nodes, weights = hermgauss(64)
T, weights = sqrt(2) * nodes, weights / sqrt(np.pi)
mu = exp(-0.5)
v = (1 + exp(-2)) / 2 - mu**2
p = (cos(T) - mu) / sqrt(v)
dp = -sin(T) / sqrt(v)
k = (1 - exp(-2)) / (2 * v)
eps, sigma, energy, n = 0.35, 0.3, 3, 40
assert np.allclose([weights @ p, weights @ (p*p), weights @ (dp*dp)], [0, 1, k])
rng = np.random.default_rng(304)
V, Z = rng.standard_normal((2, len(T)))
for eta in [1, 0.1, 0.01, 0.001]:
    c = sqrt(1 - eta**2)
    a = sqrt(energy - eps**2 * c**2 * k / 2)
    q = a * (sin(T) - mu*T) / sqrt(v)
    W = c*p + eta*Z
    means = []
    for s in [1, -1]:
        g = a*p - s*eps*c*dp/sqrt(2)
        assert np.allclose([weights @ g, weights @ (g*g)], [0, energy])
        means.append(q - s*eps*c*p/sqrt(2) + eps*(V + s*W)/sqrt(2))
    assert np.allclose(means[0] - means[1], sqrt(2)*eps*eta*Z)
    x, w = roots_genlaguerre(120, n/2 - 1)
    integrated = w @ ndtr(-eps*eta*np.sqrt(x)/sigma) / w.sum()
    risk = t.cdf(-sqrt(n)*eps*eta/(sqrt(2)*sigma), n)
    assert abs(risk - integrated) < 1e-12
    print(f"eta={eta:g} minimax_sum_sin2={risk:.9f}")
