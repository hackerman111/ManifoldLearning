"""Check both exact-mass paths by bisection and explicit observation contrasts."""
from itertools import product
from math import isclose, sqrt


def information(t, variances):
    data = [(0.0, 0.0, 0.0)]
    for v, q, z2 in zip(variances, (3 / 8, sqrt(3) / 8), (2, 1)):
        z1 = sqrt((q - v / 250) * 10 - z2**2 / 2)
        for signs in product((-1, 1), repeat=3):
            x = (signs[0] * z1, signs[1] * z2, signs[2] * sqrt(v))
            data.extend([x, x])

    def weights(alpha):
        return [max(0, 1 - (t * (x*x + y*y/2 + alpha**2 * z*z))**2)
                for x, y, z in data]

    lo, hi = 0.0, 1.0
    for _ in range(65):
        mid = (lo + hi) / 2
        if sum(weights(mid)) > 30:
            lo = mid
        else:
            hi = mid
    w = weights((lo + hi) / 2)
    mass = sum(w)
    assert isclose(mass, 30, abs_tol=1e-12)
    mean = [sum(wi * point[j] for wi, point in zip(w, data)) / mass for j in (0, 1)]
    z = [(x-mean[0], y-mean[1]) for x, y, _ in data]
    a = [wi/mass for wi in w]
    ridge = 0.37
    g11 = ridge + sum(ai*x*x for ai, (x, y) in zip(a, z))
    g12 = sum(ai*x*y for ai, (x, y) in zip(a, z))
    g22 = ridge + sum(ai*y*y for ai, (x, y) in zip(a, z))
    p = [ai*(g11*y-g12*x)/(g11*g22-g12*g12) for ai, (x, y) in zip(a, z)]
    signal = sum(pi*(x*x/2+y) for pi, (x, y, _) in zip(p, data))
    return signal**2 / sum(pi*pi for pi in p)


if __name__ == "__main__":
    for variances, sign in (((16, 1), 1), ((1, 16), -1)):
        before = information(0.1, variances)
        after = information(0.10001, variances)
        assert sign*(after-before) > 0
        print(variances, before, after)
