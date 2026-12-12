"""Independent exact checks for the basis path, padding and scalar rounding."""

import sympy as S

q = S.Rational
z = S.symbols("z", nonnegative=True)  # sin(theta)^2
G = S.diag(((1 - z) ** 2 + z**2) / 4, q(1, 4))
gap = S.factor(G[1, 1] - G[0, 0])
assert gap == z * (1 - z) / 2 or S.expand(gap - z * (1 - z) / 2) == 0
assert S.simplify(G.trace() + gap) == q(1, 2)
assert (G.trace().subs(z, q(1, 2)), gap.subs(z, q(1, 2))) == (q(3, 8), q(1, 8))
# Four labels versus three equal active labels. For the latter use
# one up direction and a reflected pair with vertical projection 1/4.
K = S.diag(q(1, 4), q(1, 12))
assert S.diag(q(1, 2) ** 2, 3 * q(1, 6) ** 2) == K
P = S.diag(1, 0)
pair = S.diag(q(5, 4), q(3, 4))  # reflected pure projectors sum
assert (P + pair) / 9 == K and (3 * K)[0, 0] - (3 * K)[1, 1] == q(1, 2)
from mpmath import iv

iv.dps = 40
for x, expected in [(1 - iv.sqrt(3) / 4, 987013), (iv.mpf(11) / 20, 992774)]:
    H = -(x * iv.ln(x) + (1 - x) * iv.ln(1 - x)) / iv.ln(2)
    assert abs(10**6 * H - expected) < iv.mpf("0.5")
print(
    "PASS: basis path, four-label counterexample, scalar rounding (interval arithmetic)."
)
