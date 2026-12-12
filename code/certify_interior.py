"""Exact rational certificate for one interior fibre. Run with Python, not -O.

w is the least weight; k=|u^2 n1 + v^2 n2|^2. Write P=uv, S=u+v,
T=u^2+v^2, d2=(u-v)^2. The two triangle constraints are F>=0, H>=0.
Relative to the first resultant, the vector u n1+v n2 has components
S(k-d2*T)/(2*P*sqrt(k)), +/-sqrt(d2*F)/(2*P*sqrt(k)); the vector w n3
has components Z/(2*w*sqrt(k)), +/-sqrt(H)/(2*w*sqrt(k)). Thus
s=(M +/- sqrt(R))/D. All calculations below use integers/rationals.
"""

from math import comb, factorial
import sympy as sp
from sympy import Rational as Q

w, k = sp.symbols("w k")
t, g2 = Q(19, 50), Q(361, 5000)
S, T = 1 - w, t - w**2
P = (S**2 - T) / 2
d2 = S**2 - 4 * P
Z = g2 - k - w**4
F = (T**2 - k) * (k - d2 * S**2)
H = 4 * k * w**4 - Z**2
D = 2 * k * w * P
M = D * t + 2 * k * w * (k - T**2 + 2 * P**2) + S * (k - d2 * T) * Z
R = d2 * F * H
lo, hi = Q("0.2585465"), Q("0.5416373")
# d2>=0 and (1-3w)^2 >= d2 are respectively reality and v>=w.
constraints = (d2, (1 - 3 * w) ** 2 - d2, F, H)
L, U = M - lo * D, hi * D - M
tests = (L, U, L**2 - R, U**2 - R)


def bernstein(poly):
    """Positive multiple of the tensor Bernstein coefficients on initial box.
    For degree m, x^i has coefficient binom(a,i)/binom(m,i) at index a.
    Clear power-basis denominators and scale additionally by m! n!.
    """
    x, y = sp.symbols("x y")
    q = sp.Poly(poly.subs({w: (3 + 2 * x) / 20, k: (1 + 2 * y) / 25}), x, y)
    q = q.clear_denoms(convert=True)[1]
    m, n = q.degree_list()
    terms = [
        (i, j, int(c) * (factorial(m) // comb(m, i)) * (factorial(n) // comb(n, j)))
        for (i, j), c in q.terms()
    ]
    return [
        [sum(c * comb(a, i) * comb(b, j) for i, j, c in terms) for b in range(n + 1)]
        for a in range(m + 1)
    ]


def halves(row):
    """de Casteljau at 1/2; common positive scale factor 2^degree."""
    left, right = [], []
    while row:
        shift = len(row) - 1
        left.append(row[0] << shift)
        right.append(row[-1] << shift)
        row = [a + b for a, b in zip(row, row[1:])]
    return left, right[::-1]


def subdivide(b):
    # Split the inner coordinate and transpose, alternating axes at each level.
    for block in zip(*(halves(row) for row in b)):
        yield list(zip(*block))


def prove():
    initial = [bernstein(p) for p in constraints + tests]
    stack = [(0, initial)]
    outside = verified = deepest = 0
    while stack:
        depth, b = stack.pop()
        deepest = max(deepest, depth)
        # Bernstein basis functions are nonnegative and sum to one.
        if any(max(map(max, a)) < 0 for a in b[:4]):
            outside += 1
        elif all(min(map(min, a)) > 0 for a in b[4:]):
            verified += 1
        else:
            if depth >= 120:
                raise ArithmeticError("unresolved box")
            stack.extend(
                (depth + 1, child) for child in zip(*(subdivide(a) for a in b))
            )
    print(
        "infeasible leaves:",
        outside,
        "certified leaves:",
        verified,
        "max depth:",
        deepest,
    )


def witness(x, y, bound, sign):
    # sign=-1: s_minus < bound; sign=+1: s_plus > bound.
    point = {w: Q(x), k: Q(y)}
    assert Q(3, 20) <= point[w] <= Q(1, 4) and Q(1, 25) <= point[k] <= Q(3, 25)
    assert all(c.subs(point) >= 0 for c in constraints)
    z = sign * (Q(bound) * D - M).subs(point)
    assert z < 0 or R.subs(point) > z**2
    print("verified witness w =", x, "k =", y, "for s", "<" if sign < 0 else ">", bound)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions must be enabled")
    # w<=1/3. d2 increases on [0,1/3], (1-3w)^2-d2 decreases there.
    assert d2.subs(w, Q(3, 20)) < 0 and constraints[1].subs(w, Q(1, 4)) < 0
    assert P.subs(w, Q(1, 4)) > 0  # P decreases on the box
    # g-w^2 <= sqrt(k) <= g+w^2.
    assert Q("0.268") ** 2 < g2 < Q("0.269") ** 2
    assert (Q("0.268") - Q(1, 16)) ** 2 > Q(1, 25)
    assert (Q("0.269") + Q(1, 16)) ** 2 < Q(3, 25)
    witness("0.2033041", "0.09533176", "0.2585466", -1)
    witness("0.156949913", "0.059568848", "0.5416372", 1)
    prove()
    print("0.2585465 < s_min < 0.2585466; 0.5416372 < s_max < 0.5416373")
