"""Generate Figure 1 and its numerical coordinates from the analytic formulae."""

from pathlib import Path
import csv
from math import sqrt
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Omit variable PDF dates and fix the EPS creation timestamp.
os.environ["SOURCE_DATE_EPOCH"] = "0"
OUT = Path(__file__).resolve().parents[1] / "figures"
BLUE, GREEN, RED, FILL = "#16456c", "#0a756d", "#993b26", "#d4e8ee"


def roots(t):
    """Stable expressions for sqrt(s_min) and sqrt(s_max) on the scalar line."""
    if t in (1 / 3, 1 / 2):
        return 0.0, 0.0
    a = (2 + sqrt(6 * t - 2)) / 6
    upper = (1 + sqrt(6 * t - 2)) / 3
    z = sqrt(t / 2)
    # Closure for equal weights e,e and a third weight d gives r=d*|1-d/e|.
    w = 1 - 2 * a
    low = w * abs(1 - w / a)
    high = upper * abs(1 - 2 * upper / (1 - upper)) if upper <= z else 1 - 2 * z
    # Independently evaluate Corollary 6.1, including the change of branch.
    for u, r in ((a, low), (min(upper, z), high)):
        q = u * (u * u - u + (1 - t) / 2)
        assert abs(r * r - (1 + 6 * t + t * (2 * t - 1) / q)) < 1e-10
    assert 0 <= low <= high + 1e-12
    return low, high


def main():
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.labelsize": 10,
        }
    )
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.65, 2.7), layout="constrained")
    t = np.unique(
        np.r_[np.linspace(1 / 3, 1 / 2, 200), (1 + np.linspace(0, 1, 400) ** 2) / 2]
    )
    low = np.sqrt(np.maximum(0, 2 * t - 1))
    ax.fill_between(t, low, t, color=FILL)
    ax.plot(t, t, c=BLUE)
    ax.plot([1 / 3] * 2, [0, 1 / 3], c=BLUE)
    ax.plot(t[t >= 0.5], low[t >= 0.5], c=BLUE)
    ax.plot([1 / 3, 0.5], [0, 0], ls="--", lw=1.7, c=GREEN)
    ax.scatter([1 / 3, 0.5], [0, 0], s=15, c=BLUE, zorder=3)
    ax.annotate(
        "",
        xy=(3 / 8, 1 / 8),
        xytext=(0.5, 0),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.6),
    )
    ax.set(xlabel="Trace $t$", ylabel="Gap $g$", xlim=(0.32, 1.02), ylim=(-0.035, 1.03))
    ax.set_xticks([1 / 3, 0.5, 0.75, 1], ["1/3", "1/2", "3/4", "1"])
    ax.set_title("(a)  Attainable data", loc="left", fontsize=10)

    # Include the cusp U = sqrt(t/2) and the marked example exactly on the grid.
    x = np.unique(np.r_[np.linspace(1 / 3, 0.5, 600), 2 * (sqrt(2) - 1) ** 2, 3 / 8])
    lo, hi = np.array([roots(v) for v in x]).T
    bx.fill_between(x, lo, hi, color=FILL)
    bx.plot(x, lo, color=GREEN, ls="--", label=r"$r_{\min}$")
    bx.plot(x, hi, color=BLUE, label=r"$r_{\max}$")
    bx.plot([3 / 8, 3 / 8], roots(3 / 8), c=RED, lw=2)
    bx.set(xlabel="Trace $t$", ylabel="Marginal Bloch length $r$", ylim=(-0.008, 0.19))
    bx.set_xticks([1 / 3, 3 / 8, 0.45, 0.5], ["1/3", "3/8", "0.45", "1/2"])
    bx.set_title("(b)  Scalar data ($g=0$)", loc="left", fontsize=10)
    bx.legend(frameon=False, loc="upper right", fontsize=8)
    fig.savefig(OUT / "domain.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(OUT / "domain.eps")
    plt.close(fig)
    with (OUT / "coordinates.csv").open("w", newline="", encoding="ascii") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["panel", "t", "lower", "upper"])
        for panel, rows in [("a", zip(t, low, t)), ("b", zip(x, lo, hi))]:
            for row in rows:
                writer.writerow([panel] + [format(value, ".17g") for value in row])


if __name__ == "__main__":
    main()
