from math import exp, pi, sqrt
from random import Random
import cmath


def main():
    rng = Random(1927)
    n = 50000
    eps = 0.2
    total1 = total2 = 0j
    for _ in range(n):
        x1 = rng.gauss(0, 1)
        x2 = rng.gauss(0, 1)
        noise = rng.choice((-pi, pi)) if x2 < 0 else 0.0
        phase = cmath.exp(1j * (eps * x1 + noise))
        total1 += x1 * phase
        total2 += x2 * phase
    target = sqrt(2 / pi) * exp(-eps**2 / 2)
    print("Population column:", (0, target))
    print("Empirical column:", (total1 / n, total2 / n))


if __name__ == "__main__":
    main()
