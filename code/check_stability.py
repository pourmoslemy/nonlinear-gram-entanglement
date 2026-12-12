"""Exact one-bit instances and a deterministic noisy-tree sanity check."""

import sympy as S
import numpy as np

u = S.symbols("u")
t = S.Rational(41, 100)
Q = u * (u**2 - u + (1 - t) / 2)
J = t**2 + (t - 1) / 2 + 6 * Q
A = (2 + S.sqrt(6 * t - 2)) / 6
hi = S.Rational(1, 2)
assert A < hi < (1 + S.sqrt(6 * t - 2)) / 3
assert J.subs(u, hi) == S.Rational(9, 100) ** 2
assert S.factor(J - S.Rational(9, 100) ** 2).subs(u, hi) == 0
# Exact root isolation over a larger rational interval, then compare to A.
for gap, expected in [(S.Rational(9, 100), True), (S.Rational(1, 10), False)]:
    roots = S.real_roots(J - gap**2)
    assert any(bool(A <= v) and bool(v <= hi) for v in roots) == expected

rng = np.random.default_rng(17)
noise = 1e-5
for _ in range(128):
    x = rng.normal(size=(3, 2)) + 1j * rng.normal(size=(3, 2))
    x /= np.linalg.norm(x)
    p = np.sum(abs(x) ** 2, axis=1)
    D = [np.outer(v, v.conj()) for v in x]

    def perturb():
        a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        a = a + a.conj().T
        return noise * a / np.linalg.norm(a, 2)

    Dh = [v + perturb() for v in D]
    lam, V = np.linalg.eigh(Dh[0])
    y = V[:, -1] * np.sqrt(lam[-1])
    y *= np.exp(-1j * np.angle(np.vdot(x[0], y)))
    e0 = np.linalg.norm(y - x[0]) / np.sqrt(p[0])
    pstar = p[0]
    for i in range(2):
        Rs = []
        for theta in [0, np.pi / 2]:
            v = (x[i] + np.exp(-1j * theta) * x[i + 1]) / np.sqrt(2)
            Rs.append(2 * (np.outer(v, v.conj()) + perturb()) - Dh[i] - Dh[i + 1])
        B = (Rs[0] - 1j * Rs[1]) / 2
        y = B.conj().T @ y / np.trace(Dh[i])
        pstar = min(pstar, p[i + 1])
        assert 2 * noise < pstar
        factor = (1 + 4 * noise / pstar) / (1 - 2 * noise / pstar)
        assert (
            np.linalg.norm(y - x[i + 1]) / np.sqrt(p[i + 1])
            <= factor ** (i + 1) * (1 + e0) - 1 + 1e-13
        )
print("PASS: two exact one-bit instances; 128 perturbed two-edge trees (fixed seed).")
