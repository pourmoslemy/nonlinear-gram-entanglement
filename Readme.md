# Nonlinear Gram map: reproducible calculations

**Manuscript author:** [Alireza Pourmoslemi](https://orcid.org/0000-0002-4008-0186)  
Department of Mathematics, Payame Noor University, Tehran, Iran  
**Correspondence:** [a_pourmoslemy@pnu.ac.ir](mailto:a_pourmoslemy@pnu.ac.ir)

Software for **A Nonlinear Gram Map and the Determination of Entanglement in Pure Qutrit–Qubit States**. [Archived software v3.0.0](https://doi.org/10.5281/zenodo.25115822) was released under the earlier manuscript title *A Nonlinear Gram Map on a Hilbert C\*-Module and the Determination of Entanglement*. The mathematical arguments and the rational enclosure are in the article itself. No private inputs, downloaded datasets, notebook state, computer algebra licence or TeX installation are needed to run the checks.

## Run from a fresh checkout

Use CPython 3.11 with a virtual environment. On Linux or macOS:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
```

On Windows use `py -3.11 -m venv .venv` and replace `python` in the last two commands by `.venv\Scripts\python.exe`. Do not enable `-O` or `PYTHONOPTIMIZE`. After installation the checks run offline. Success ends with `All checks passed.` A failed assertion, mismatch or unresolved box gives a nonzero exit status.

The runner checks `SHA256SUMS`, copies the scripts to a temporary directory and creates all outputs there. It does not replace the recorded files. To reproduce **only Appendix A**, run `python code/certify_interior.py` with SymPy 1.14.0 and mpmath 1.3.0 installed. It checks both witnesses, proves the outer bounds and prints the leaf counts. No floating-point optimizer enters the certificate.

## Map from paper to code

- Section 3: `code/check_module.py` checks the convention `X = conjugate(C)`, Gram matrices, covariance and degree-four scaling. Output: `results/module.txt`.
- Sections 5–6: `code/check_examples.py` verifies the Newton-sum identity, the two nonscalar ensembles and both endpoints for `G = 3 I / 16`. Output: `results/examples.json`. These endpoints are converted to bits, in reverse order, by the decreasing binary entropy function.
- Section 6: `code/check_onebit.py` verifies the polynomial criterion and explicit triangle closures (`results/onebit.json`). `code/figure.py` creates `figures/domain.pdf`, `figures/domain.eps` and `figures/coordinates.csv`. The ordinate columns are the lower and upper gaps for panel a, and the lower and upper marginal Bloch lengths for panel b. Only the plotted curves use sampled coordinates; the bounds are analytic.
- Sections 6–7: `code/check_basis.py` checks the rotation path, the four-label counterexample and the two six-decimal entropy roundings by interval arithmetic (`results/basis.txt`).
- Section 8: `code/check_encodings.py` checks the transpose, relative phases, SVD and block reconstruction using exact examples, five fixed numerical inputs and 64 random complex inputs (seed 320711). `code/check_stability.py` tests both one-bit decisions at trace 41/100 and 128 perturbed two-edge paths (seed 17). Outputs: `results/encodings.json`, `results/stability.txt`.
- Appendix A: `code/check_reduction.py` verifies the symbolic reduction independently from the projections onto the common side, then compares its polynomials with those used by `code/certify_interior.py`. Outputs: `results/reduction.txt`, `results/certificate.txt`. The rational computation concerns **squared marginal Bloch lengths**, not bits. It uses `t=19/50`, `g²=361/5000`; the 138 discarded and 209 certified leaves reach depth 55. The bounds are `0.2585465 < s_min < 0.2585466` and `0.5416372 < s_max < 0.5416373`.

These tests are not a proof of the full classification, a general quantifier-elimination calculation, or a statistical analysis of measurement counts.

## Comparison modes

`python reproduce.py --strict` requires identical result text (including Python version and floating-point diagnostics) and byte-identical PDF, EPS and CSV. The reference environment is CPython 3.11.16, Linux x86-64, the packages in `requirements.txt`, single-threaded BLAS. Other operating systems, fonts, BLAS implementations or Python patch versions can change those bytes.

Default mode still requires identical algebraic results and certificate text. It allows Python patch metadata to differ, requires all reconstruction residuals below 1e-10, compares the two floating-point entropies to within 1e-14 and, if the figure bytes differ, compares the plot coordinates within 1e-12, checks the EPS header and compares 144 dpi PDF renders (mean absolute channel difference below 1 on a 0–255 scale). The rendering check is not an algebraic certificate.

Optional, **earlier draft only**: `python reproduce.py --paper /path/to/manuscript` also validates the matching LaTeX sources and two figure files against `paper.sha256`. This option is unnecessary for a standalone checkout. The PDF is not hashed here because TeX engines insert build metadata. Adding author or deposit information to the manuscript changes the source hash; regenerate `paper.sha256` and `SHA256SUMS` together before tagging a new version.

`SHA256SUMS` covers the computations and reference artefacts, not mutable release metadata. The checksums in `paper.sha256` refer to the earlier draft, not the revised manuscript. Use `python reproduce.py` without `--paper` to reproduce the software results.
