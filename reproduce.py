"""Run all checks without changing the reference data or the paper."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
TESTS = {
    "check_module": "module.txt",
    "check_examples": "examples.json",
    "check_onebit": "onebit.json",
    "check_basis": "basis.txt",
    "check_encodings": "encodings.json",
    "check_stability": "stability.txt",
    "check_reduction": "reduction.txt",
    "certify_interior": "certificate.txt",
}


def require(ok, label):
    if not ok:
        raise RuntimeError(label)


def verify_manifest():
    for line in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        require(
            hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == digest,
            "Changed file: " + name,
        )
    print("PASS  archive integrity")


def compare_result(name, text, strict):
    ref = (ROOT / "results" / name).read_text(encoding="utf-8")
    if text == ref:
        return "identical"
    require(
        not strict and name in {"examples.json", "encodings.json"},
        "Result differs: " + name,
    )
    got, expected = json.loads(text), json.loads(ref)
    if name == "examples.json":
        key = "isotropic_entropy_bits_approx"
        values, target = got.pop(key), expected.pop(key)
        require(
            len(values) == len(target)
            and all(abs(a - b) < 1e-14 for a, b in zip(values, target)),
            "Entropy mismatch",
        )
    else:
        got.pop("python")
        expected.pop("python")
        err = got["numerical"].pop("max_errors")
        ref_err = expected["numerical"].pop("max_errors")
        require(
            err.keys() == ref_err.keys() and all(0 <= e < 1e-10 for e in err.values()),
            "Floating-point regression",
        )
    require(got == expected, "Exact fields differ: " + name)
    return "within documented tolerance"


def compare_figure(out, strict):
    ref = ROOT / "figures"
    files = ["domain.pdf", "domain.eps", "coordinates.csv"]
    if all((out / name).read_bytes() == (ref / name).read_bytes() for name in files):
        return "identical PDF, EPS and coordinates"
    require(not strict, "Figure files differ in strict mode")

    def rows(folder):
        with (folder / "coordinates.csv").open() as f:
            return list(csv.reader(f))[1:]

    a, b = rows(out), rows(ref)
    require(len(a) == len(b), "Figure row count")
    for x, y in zip(a, b):
        require(
            len(x) == len(y) == 4
            and x[0] == y[0]
            and all(
                math.isclose(float(i), float(j), rel_tol=0, abs_tol=1e-12)
                for i, j in zip(x[1:], y[1:])
            ),
            "Changed plot coordinates",
        )
    import pymupdf
    import numpy as np

    def render(folder):
        with pymupdf.open(folder / "domain.pdf") as doc:
            require(len(doc) == 1, "Expected a single figure page")
            pix = doc[0].get_pixmap(dpi=144, alpha=False)
            return np.frombuffer(pix.samples, dtype=np.uint8).reshape(
                pix.height, pix.width, 3
            )

    x, y = render(out), render(ref)
    require(
        x.shape == y.shape and np.mean(abs(x.astype(float) - y)) < 1.0,
        "Rendered PDF differs",
    )
    require((out / "domain.eps").read_bytes().startswith(b"%!PS-Adobe"), "Missing EPS")
    return "coordinates and PDF within tolerance; EPS generated"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Compare output text and figure bytes exactly",
    )
    parser.add_argument(
        "--paper",
        type=Path,
        help="Optional directory containing the matching LaTeX source",
    )
    args = parser.parse_args()
    require(
        __debug__ and not os.environ.get("PYTHONOPTIMIZE"), "Do not disable assertions"
    )
    verify_manifest()
    with tempfile.TemporaryDirectory() as d:
        work = Path(d)
        shutil.copytree(ROOT / "code", work / "code")
        env = dict(
            os.environ,
            MPLCONFIGDIR=str(work / "mpl"),
            PYTHONHASHSEED="0",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
        )
        for script in [*TESTS, "figure"]:
            text = subprocess.check_output(
                [sys.executable, "-B", f"code/{script}.py"],
                cwd=work,
                env=env,
                text=True,
                encoding="utf-8",
            )
            status = (
                compare_figure(work / "figures", args.strict)
                if script == "figure"
                else compare_result(TESTS[script], text, args.strict)
            )
            print(f"PASS  {script}: {status}", flush=True)
    if args.paper:
        for line in (ROOT / "paper.sha256").read_text().splitlines():
            digest, name = line.split("  ", 1)
            require(
                hashlib.sha256((args.paper / name).read_bytes()).hexdigest() == digest,
                "Manuscript file differs: " + name,
            )
        print("PASS  matching LaTeX sections and figure files")
    print("All checks passed.")


if __name__ == "__main__":
    main()
