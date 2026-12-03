"""Check two exact-mass bandwidth trajectories with the compact production kernel."""
from math import sqrt

T0 = 0.10
S0 = 0.004
Q0 = (3/8, sqrt(3)/8)
TARGET = sum(q*q for q in Q0)


def point(t, v):
    u = [(q - S0 * b) / T0 for q, b in zip(Q0, v)]
    a = sum(b*b for b in v)
    b = t * sum(x*y for x, y in zip(u, v))
    c = t*t * sum(x*x for x in u) - TARGET
    s = -c / (b + sqrt(b*b - a*c))
    q = [t*x + s*y for x, y in zip(u, v)]
    w = [1-x*x for x in q]
    ncp = 16*(4*w[0]+w[1])**2 / (4*w[0]**2+w[1]**2)
    mass = 1+16*sum(w)
    assert all(0 < x < 1 for x in q) and 0 < s < t
    assert abs(mass-30) < 1e-12
    return s, ncp, mass


if __name__ == "__main__":
    for v, direction in [((16, 1), 1), ((1, 16), -1)]:
        a, b = (point(t, v) for t in (T0, T0+0.00001))
        assert abs(a[0]-S0) < 1e-14
        assert direction*(b[1]-a[1]) > 0
        print(f"v={v} mass={a[2]:.7f} NCP/(eps/sigma)^2 {a[1]:.12f} -> {b[1]:.12f}")
