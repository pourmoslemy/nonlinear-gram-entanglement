"""Exact checks used in paper.tex; no general quantifier elimination is run.
Run with Python 3 and SymPy.
"""

import json
from sympy import Matrix, Rational as R, sqrt, simplify, expand, symbols, N, log


def equal(lhs, rhs):
    if simplify(lhs - rhs) != 0:
        raise AssertionError(f"{lhs} != {rhs}")


def check_witness(p, directions, trace, target, s):
    # target is the *signed* z component of the unnormalized G, not its norm.
    equal(sum(p), 1)
    if not all(simplify(z).is_positive for z in p):
        raise AssertionError("weights must be positive in these examples")
    V = Matrix(directions)
    K = V * V.T
    for i in range(3):
        equal(K[i, i], 1)
    equal(K.det(), 0)
    a = Matrix([z**2 for z in p])
    v = Matrix(p)
    equal(sum(a), trace)
    Gvector = V.T * a
    for i, expected in enumerate((0, 0, target)):
        equal(Gvector[i], expected)
    equal((v.T * K * v)[0], s)
    if s in (0, R(1, 25)):
        # Also verify the entire original rho_B for the two diagonal examples.
        for z, z0 in zip(V.T * v, (0, 0, sqrt(s))):
            equal(z, z0)


def H(r):
    v = (1 + r) / 2
    return float(N(-v * log(v, 2) - (1 - v) * log(1 - v, 2), 16))


def main():
    # 2 m_5 - m_4 in the closed-triangle identity, by Newton recurrence.
    t, q = symbols("t q")
    m = [3, 1, t]
    for j in range(3, 6):
        m.append(expand(m[j - 1] - (1 - t) * m[j - 2] / 2 + q * m[j - 3]))
    equal(2 * m[5] - m[4], t * (2 * t - 1) + (1 + 5 * t) * q)

    up, down = (0, 0, 1), (0, 0, -1)
    trace, gap = R(41, 100), R(9, 100)  # eigenvalues 1/4 and 4/25
    p = (R(1, 2), (5 + sqrt(7)) / 20, (5 - sqrt(7)) / 20)
    check_witness(p, [up, down, down], trace, gap, 0)
    p = ((6 + sqrt(14)) / 20, (6 - sqrt(14)) / 20, R(2, 5))
    check_witness(p, [up, up, down], trace, gap, R(1, 25))

    # Both endpoints for t=3/8 and g=0 (sharpness by monotonicity in paper).
    t = R(3, 8)
    A = (2 + sqrt(6 * t - 2)) / 6
    w = 1 - 2 * A
    z = -(w**2) / (2 * A**2)
    x = sqrt(1 - z**2)
    r0, r1 = R(1, 10), 1 - sqrt(3) / 2
    check_witness((A, A, w), [(x, 0, z), (-x, 0, z), up], t, 0, r0**2)
    C = sqrt(t / 2)
    D = sqrt(2 * t - 1 + 2 * C - 3 * C**2)
    check_witness((C, (1 - C + D) / 2, (1 - C - D) / 2), [up, down, down], t, 0, r1**2)
    for u, r in [(A, r0), (C, r1)]:
        Q = u * (u**2 - u + (1 - t) / 2)
        equal(1 + 6 * t + t * (2 * t - 1) / Q, r**2)
    return {
        "exact_assertions": "passed",
        "triangle_identity": "verified symbolically",
        "anisotropic_diagonal_G": ["1/4", "4/25"],
        "anisotropic_witness_r_squared": ["0", "1/25"],
        "isotropic_diagonal_G": ["3/16", "3/16"],
        "isotropic_endpoint_r": [str(r0), str(r1)],
        "isotropic_entropy_bits_approx": [H(r1), H(r0)],
        "general_QE_executed": False,
    }


if __name__ == "__main__":
    print(json.dumps(main(), indent=2))
