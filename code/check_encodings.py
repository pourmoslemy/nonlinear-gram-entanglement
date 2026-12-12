"""Reproducible checks for pure 3 x 2 kets in row-major order. Run from any directory.
Print JSON. Failed checks raise even with python -O.
"""

import json
import platform
import numpy as np
import sympy as sp


def require(value, label):
    if not value:
        raise AssertionError(label)


def exact():
    M, I, h = sp.Matrix, sp.I, sp.sqrt(2)
    vec = lambda c: c.reshape(6, 1)

    def data(c):
        rows = [c.row(i).T for i in range(3)]
        d = [r * r.H for r in rows]
        return c.H * c, c * c.H, sum((b * b for b in d), sp.zeros(2)), d

    a = M([[1, 0], [0, 1], [0, 0]]) / h
    b = M([[1, 0], [0, -1], [0, 0]]) / h
    q = vec(a) * vec(a).H
    require(data(a) == data(b), "Bell: equal right and left Grams, G, labelled blocks")
    R, L, G, D = data(a)
    require(R == sp.eye(2) / 2 and G == sp.eye(2) / 4, "raw G is not the right Gram")
    p = [(vec(k).H * q * vec(k))[0] for k in [a, b]]
    require(p == [1, 0], "Bell projector")
    c = M([[1, I], [0, 0], [0, 0]]) / h
    R, _, _, D = data(c)
    rhoB = sum(D, sp.zeros(2))
    require(rhoB == R.T and R != rhoB, "complex transpose witness")
    effect = rhoB
    probs = [(z * effect).trace() for z in [rhoB, R]]
    require(probs == [1, 0], "conjugation changes local predictions")
    # Both marginals unchanged even for unequal Schmidt coefficients.
    n = M([[1, 0], [0, 2], [0, 0]]) / sp.sqrt(5)
    m = M([[1, 0], [0, 2 * I], [0, 0]]) / sp.sqrt(5)
    require(
        data(n) == data(m) and vec(n) * vec(n).H != vec(m) * vec(m).H,
        "nondegenerate witness",
    )
    return {
        "Bell_raw_G_diagonal": ["1/4", "1/4"],
        "Bell_right_Gram_diagonal": ["1/2", "1/2"],
        "Bell_projection_probabilities": [int(v) for v in p],
        "complex_local_test_rhoB_vs_right_Gram": [int(v) for v in probs],
        "unequal_Schmidt_weights_pair": ["1/5", "4/5"],
    }


def experiment():
    seed = 320711
    rng = np.random.default_rng(seed)

    def gauss(shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    def unit(x):
        return x / np.linalg.norm(x)

    def projector(v):
        return np.outer(v, v.conj())

    def cross(x, y):
        return np.outer(x, y.conj())

    def inv_edge(x, k):
        return k.conj().T @ x / np.vdot(x, x).real

    def quad(v, e):
        return np.vdot(v, e @ v).real.item()

    def partial_trace(rho):
        return np.trace(rho.reshape(3, 2, 3, 2), axis1=0, axis2=2)

    # Construct a decoder from a labelled diagonal and directed path blocks only.
    def path_decoder(diag, links):
        nz = [i for i, d in enumerate(diag) if np.trace(d).real > 0]
        l, u = np.linalg.eigh(diag[nz[0]])
        rows = np.zeros((3, 2), complex)
        rows[nz[0]] = np.sqrt(l[-1]) * u[:, -1]
        for i, j in zip(nz, nz[1:]):
            rows[j] = inv_edge(rows[i], links[(i, j)])
        return rows

    worst = {}

    def check(key, d):
        err = float(np.linalg.norm(d))
        require(np.isfinite(err) and err < 1e-10, key)
        worst[key] = max(worst.get(key, 0.0), err)

    bell = np.array([[1, 0], [0, 1], [0, 0]], complex) / np.sqrt(2)
    fixed = [
        bell,
        unit(np.array([[1, 1j], [0, 0], [0, 0]], complex)),
        unit(np.array([[1, 0], [0, 0], [0, 1j]], complex)),
        unit(np.array([[0, 0], [0, 0], [1, 1j]], complex)),
        unit(np.outer([1, 2j, 1 + 1j], [1, -1j])),
    ]
    for c in fixed + [unit(gauss((3, 2))) for _ in range(64)]:
        v = c.ravel()
        rho = projector(v)
        phase = np.exp(0.731j)
        d = [projector(x) for x in c]
        nz = [i for i, x in enumerate(c) if np.linalg.norm(x) > 0]
        edges = {(i, j): cross(c[i], c[j]) for i, j in zip(nz, nz[1:])}
        # Synthesize each off-diagonal block from unnormalized conditional operators
        # for a projected superposition label (use the joint projector, not x_i+x_j directly).
        for (i, j), k in edges.items():
            parts = []
            for theta in (0, np.pi / 2):
                a = np.zeros(3, complex)
                a[[i, j]] = [1, np.exp(1j * theta)]
                a /= np.sqrt(2)
                op = np.kron(a.conj()[None, :], np.eye(2))
                parts.append(2 * op @ rho @ op.conj().T - d[i] - d[j])
            check("interference_block", (parts[0] - 1j * parts[1]) / 2 - k)
        u, s, vh = np.linalg.svd(c, full_matrices=False)
        pair = (c.copy(), c.conj().T.copy())
        check("adjoint_consistency", pair[1] - pair[0].conj().T)
        check("transpose", partial_trace(rho) - (c.conj().T @ c).T)
        check(
            "weights", np.sort(np.linalg.eigvalsh(partial_trace(rho))) - np.sort(s**2)
        )
        check("global_phase", projector(phase * v) - rho)
        # Nonprojective, nontrivial joint POVM effect 0 < E < I.
        x = gauss((6, 6))
        A = x.conj().T @ x
        E = A / (1.25 * np.linalg.eigvalsh(A)[-1])
        ref = np.trace(rho @ E).real
        for label, decoded in [
            ("direct", c.copy()),
            ("compact_svd", (u * s) @ vh),
            ("adjoint_pair", pair[0]),
            ("labelled_path", path_decoder(d, edges)),
        ]:
            w = decoded.ravel()
            check(label + "_projector", projector(w) - rho)
            check(label + "_Born", quad(w, E) - ref)
    # An internal rotation in a repeated singular-value space must not change the ket.
    u, s, vh = np.linalg.svd(bell, full_matrices=False)
    W = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    check("degenerate_gauge", ((u @ W) * s) @ (W.conj().T @ vh) - bell)
    # Disconnected edge set: equal diagonals and K01, but different projectors.
    x = unit(gauss((3, 2)))
    y = x.copy()
    y[2] *= 1j
    for i in range(3):
        check("disconnected_same_D", projector(x[i]) - projector(y[i]))
    check("disconnected_same_edge", cross(x[0], x[1]) - cross(y[0], y[1]))
    require(
        np.linalg.norm(projector(x.ravel()) - projector(y.ravel())) > 0.1,
        "distinct rays across cut",
    )
    return {
        "seed": seed,
        "random_complex_states": 64,
        "fixed_states": len(fixed),
        "shape": [3, 2],
        "absolute_tolerance": 1e-10,
        "max_errors": worst,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "sympy": sp.__version__,
                "exact": exact(),
                "numerical": experiment(),
            },
            indent=2,
        )
    )
