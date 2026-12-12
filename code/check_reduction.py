"""Verify the appendix reduction symbolically, before any subdivision.

Use arbitrary u,v,w,k,g^2 (without normalising the weights). Compute the
squared length from the two triangles, independently of the polynomial
form used by certify_interior.py. Check that substituting the actual
parameters of Appendix A gives those very polynomials.
"""

import sympy as sp
import certify_interior as cert


def zero(expr):
    if sp.cancel(expr) != 0:
        raise AssertionError(expr)


u, v, w, k, g2 = sp.symbols("u v w k g2")
sum12, prod, t12 = u + v, u * v, u * u + v * v
t = t12 + w * w
z = g2 - k - w**4
# Coordinates parallel to the shared side, multiplied by 2*sqrt(k).
a = k + u**4 - v**4
b = 2 * k - a
x = a / u + b / v
y = z / w
# Perpendicular components squared in the same scaling.
f = 4 * k * u**4 - a**2
h = 4 * k * w**4 - z**2
j = f * (1 / u - 1 / v) ** 2
l = h / w**2
zero(f - (t12**2 - k) * (k - (u - v) ** 2 * sum12**2))
zero(x * prod - sum12 * (k - (u - v) ** 2 * t12))
zero(x * x + j - 4 * k * (t12 + (k - u**4 - v**4) / prod))
zero(y * y + l - 4 * k * w * w)
# The two branches have midpoint m/d and squared half-distance r/d^2.
d = 2 * k * w * prod
m = (
    d * t
    + 2 * k * w * (k - t12**2 + 2 * prod**2)
    + sum12 * (k - (u - v) ** 2 * t12) * z
)
r = (u - v) ** 2 * f * h
zero(((x + y) ** 2 + j + l) * d - 4 * k * m)
zero(j * l * d**2 - 4 * k**2 * r)
# Identify the exact polynomials used by the proof program, with the
# ordered roots written explicitly. Eliminate (u-v)^2 before expansion.
assert cert.t == sp.Rational(19, 50) and cert.g2 == cert.t**2 / 2
root = sp.sqrt(2 * (cert.t - w**2) - (1 - w) ** 2)
sub = {u: (1 - w + root) / 2, v: (1 - w - root) / 2, g2: cert.g2}
for expr, target in [
    (t, cert.t),
    (prod, cert.P),
    ((u - v) ** 2, cert.d2),
    (f, cert.F),
    (h, cert.H),
    (d, cert.D),
    (m, cert.M),
    (r, cert.R),
]:
    zero(sp.expand(expr.subs(sub)) - target)
print(
    "PASS: both triangle projections, midpoint and squared half-distance; exact Appendix A polynomials."
)
