"""Check identifiability beyond the quadratic subclass on a paired design."""

from fractions import Fraction


axis = (1, 2)
linear_axis = (2, 10)
for i in range(2):
    for sign in (-1, 1):
        # z = q/sqrt(5), so sqrt(5) * (z + 5*z**3) = q + q**3.
        q = sign * axis[i]
        assert q + q**3 == sign * linear_axis[i]

det = axis[0] * linear_axis[1] - axis[1] * linear_axis[0]
loss = Fraction(det**2, sum(x*x for x in axis) * sum(x*x for x in linear_axis))
assert loss == Fraction(9, 130)
print(f"Identical fixed-design means; squared principal sine = {loss}")
