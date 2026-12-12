"""Exact checks for the module conventions, including non-real amplitudes."""

from sympy import Matrix, I, diag, eye, sqrt, simplify, zeros


def maps(X):
    D = diag(*(X * X.H).diagonal())
    return X.H * X, X.H * D * X


C = Matrix([[1, I], [2, 0], [0, 1 - I]]) / sqrt(8)
X = C.conjugate()
R, G = maps(X)
assert R.trace().simplify() == 1 and R == C.T * C.conjugate()
assert simplify(R - C.H * C) != zeros(2)
blocks = [C.row(i).T * C.row(i).conjugate() for i in range(3)]
assert simplify(R - sum(blocks, zeros(2))) == zeros(2)
assert simplify(G - sum((B**2 for B in blocks), zeros(2))) == zeros(2)
V = Matrix([[1, I], [I, 1]]) / sqrt(2)
assert V.H * V == eye(2)
for A, B in zip(maps(X * V), (R, G)):
    assert simplify(A - V.H * B * V) == zeros(2)
assert simplify(maps((1 + I) * X)[1] - 4 * G) == zeros(2)
U = Matrix([[1, 1, 0], [1, -1, 0], [0, 0, sqrt(2)]]) / sqrt(2)
assert U.H * U == eye(3)
R2, G2 = maps(U * X)
assert simplify(R2 - R) == zeros(2) and simplify(G2 - G) != zeros(2)
print(
    "PASS: conjugation, coordinate sums, covariance, quartic scaling and basis dependence."
)
