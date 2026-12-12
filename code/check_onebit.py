"""Exact independent checks of the one-bit criterion; no CAD or sampled optimizer."""

from itertools import combinations
import json
import sympy as sp


def eq(x, y):
    if sp.simplify(x - y) != 0:
        raise AssertionError(f"{x} != {y}")


def run():
    u, v = sp.symbols("u v", real=True)
    w = 1 - u - v
    p = (u, v, w)
    t = sum(x * x for x in p)
    q = u * v * w
    # Start from the pairwise inner products of the *linear-weight* closed triangle.
    g2 = sum(x**4 for x in p)
    for i, j in combinations(range(3), 2):
        k = 3 - i - j
        g2 += p[i] * p[j] * (p[k] ** 2 - p[i] ** 2 - p[j] ** 2)
    eq(sp.expand(g2 - (t**2 + (t - 1) / 2 + 6 * q)), 0)
    qt = lambda u, t: u * (u * u - u + (1 - t) / 2)
    eq(qt(u, t), q)

    def ends(t):
        A = (2 + sp.sqrt(6 * t - 2)) / 6
        U = (1 + sp.sqrt(6 * t - 2)) / 3
        J = lambda u: t**2 + (t - 1) / 2 + 6 * qt(u, t)
        return sp.simplify(J(A)), sp.simplify(J(min(U, sp.S.Half)))

    R = sp.Rational
    # Construct actual unit vectors by closing a triangle with sides p_i;
    # special cases include a zero weight, equal weights and a flat triangle.
    ws = [
        (R(1, 3),) * 3,
        (R(1, 2), R(1, 2), sp.S.Zero),
        (R(2, 5), R(7, 20), R(1, 4)),
        (R(1, 2), (5 + sp.sqrt(7)) / 20, (5 - sp.sqrt(7)) / 20),
        (R(2, 5), R(2, 5), R(1, 5)),
        (R(2, 5), R(3, 10), R(3, 10)),
    ]
    n1 = sp.Matrix([1, 0])
    checked = []
    for h, d, e in ws:
        tv = h * h + d * d + e * e
        c = sp.simplify((e * e - h * h - d * d) / (2 * h * d))
        n2 = sp.Matrix([c, sp.sqrt(1 - c * c)])
        n3 = -(h * n1 + d * n2) / e if e != 0 else n1
        eq(n2.dot(n2), 1)
        eq(n3.dot(n3), 1)
        r = h * n1 + d * n2 + e * n3
        eq(r.dot(r), 0)
        y = h * h * n1 + d * d * n2 + e * e * n3
        actual = sp.simplify(y.dot(y))
        eq(actual, tv**2 + (tv - 1) / 2 + 6 * h * d * e)
        lo, hi = ends(tv)
        if not (
            sp.simplify(actual - lo).is_nonnegative
            and sp.simplify(hi - actual).is_nonnegative
        ):
            raise AssertionError("bounds")
        checked.append([str(tv), str(actual)])
    for tv in [R(1, 3), R(1, 2)]:
        for z in ends(tv):
            eq(z, 0)
    eq(ends(R(41, 100))[1], R(9, 100) ** 2)
    # Compare the branches on either side of U=1/2 and at the crossover.
    for tv in (R(17, 50), R(3, 8), R(41, 100)):
        A = (2 + sp.sqrt(6 * tv - 2)) / 6
        U = (1 + sp.sqrt(6 * tv - 2)) / 3
        lo, hi = ends(tv)
        eq(lo, ((1 - 2 * A) * (3 * A - 1)) ** 2)
        eq(hi, (U * (3 * U - 1) / 2) ** 2 if tv <= R(3, 8) else (R(1, 2) - tv) ** 2)
    return {
        "polynomial_identity": "exact",
        "explicit_linear_triangle_witnesses_t_g_squared": checked,
        "trace_41_over_100_one_bit_max_gap": "9/100",
        "zero_gaps_at_trace_endpoints": "verified",
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
