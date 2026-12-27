"""
Independent task - Study-time Statistics.

Data: my own 8 days of study hours and the quiz mark I scored on each day
(self-created synthetic sample, see README for provenance).

Everything is computed BY HAND (plain Python loops, every step printed) and
then cross-checked against NumPy.

Run:  python study_stats.py
Outputs: output/results.txt, output/loss_vs_iteration.png
"""

import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")

# --------------------------------------------------------------------------- #
# Data (self-created)
# --------------------------------------------------------------------------- #
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun", "Mon2"]
STUDY_HOURS = [2.0, 3.5, 0.5, 4.5, 2.0, 3.0, 5.0, 1.5]
QUIZ_MARKS = [58, 72, 40, 84, 60, 66, 90, 50]

# Outlier test: one value replaced sharply (5.0 -> 25.0)
OUTLIER_HOURS = [2.0, 3.5, 0.5, 4.5, 2.0, 3.0, 25.0, 1.5]

# Constant vector test: zero spread
CONSTANT = [5, 5, 5, 5, 5, 5, 5, 5]


# --------------------------------------------------------------------------- #
# Statistics implemented from the formulas
# --------------------------------------------------------------------------- #
def mean(x):
    if len(x) == 0:
        raise ValueError("mean of an empty list is undefined")
    return sum(x) / len(x)


def median(x):
    if len(x) == 0:
        raise ValueError("median of an empty list is undefined")
    s = sorted(x)
    n = len(s)
    mid = n // 2
    return s[mid] if n % 2 else (s[mid - 1] + s[mid]) / 2


def variance(x, sample=False):
    """Population variance divides by n; sample variance divides by n - 1."""
    n = len(x)
    if sample and n < 2:
        raise ValueError("sample variance needs at least 2 values")
    m = mean(x)
    ss = sum((v - m) ** 2 for v in x)
    return ss / (n - 1 if sample else n)


def std(x, sample=False):
    return math.sqrt(variance(x, sample))


def dot(a, b):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    return sum(x * y for x, y in zip(a, b))


def covariance(a, b, sample=True):
    if len(a) != len(b):
        raise ValueError("vectors must have the same length")
    ma, mb = mean(a), mean(b)
    s = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    return s / (len(a) - 1 if sample else len(a))


def correlation(a, b):
    """Pearson r. Returns None when either vector has zero spread, because
    r = cov / (sd_a * sd_b) would divide by zero."""
    sa, sb = std(a, sample=True), std(b, sample=True)
    if sa == 0 or sb == 0:
        return None
    return covariance(a, b, sample=True) / (sa * sb)


# --------------------------------------------------------------------------- #
# Gradient descent: fit marks ~ w * hours + b by minimising MSE
# --------------------------------------------------------------------------- #
def gradient_descent(x, y, lr, steps=50):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    w = b = 0.0
    losses = []
    for _ in range(steps):
        err = (w * x + b) - y
        loss = float(np.mean(err ** 2))
        losses.append(loss)
        if not math.isfinite(loss):
            break
        w -= lr * (2 / n) * float(np.dot(err, x))
        b -= lr * (2 / n) * float(np.sum(err))
    return w, b, losses


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
class Tee:
    """Write to the console and to a file at the same time."""

    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")

    def __call__(self, *args):
        line = " ".join(str(a) for a in args)
        print(line)
        self.file.write(line + "\n")

    def close(self):
        self.file.close()


def fmt(v):
    return f"{v:.4f}"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    out = Tee(os.path.join(OUT_DIR, "results.txt"))
    x, y = STUDY_HOURS, QUIZ_MARKS
    n = len(x)

    out("=" * 70)
    out("1. DATA")
    out("=" * 70)
    out(f"{'day':<6}{'hours':>8}{'marks':>8}")
    for d, h, m in zip(DAYS, x, y):
        out(f"{d:<6}{h:>8}{m:>8}")

    # ---- calculation steps ------------------------------------------------
    out("\n" + "=" * 70)
    out("2. CALCULATION STEPS (study hours)")
    out("=" * 70)
    m = mean(x)
    out(f"Mean     = sum / n = ({' + '.join(str(v) for v in x)}) / {n}")
    out(f"         = {sum(x)} / {n} = {fmt(m)}")
    out(f"Median   : sorted = {sorted(x)}")
    out(f"           n = {n} is even -> average of 4th and 5th = "
        f"({sorted(x)[3]} + {sorted(x)[4]}) / 2 = {fmt(median(x))}")
    devs = [v - m for v in x]
    sq = [d ** 2 for d in devs]
    out("Deviations (x - mean): " + ", ".join(f"{d:+.4f}" for d in devs))
    out("Squared deviations   : " + ", ".join(f"{s:.4f}" for s in sq))
    ss = sum(sq)
    out(f"Sum of squares SS    = {fmt(ss)}")
    out(f"Population variance  = SS / n     = {fmt(ss)} / {n} = {fmt(variance(x))}")
    out(f"Sample variance      = SS / (n-1) = {fmt(ss)} / {n - 1} = {fmt(variance(x, True))}")
    out(f"Population std       = sqrt({fmt(variance(x))}) = {fmt(std(x))}")
    out(f"Sample std           = sqrt({fmt(variance(x, True))}) = {fmt(std(x, True))}")

    out("\n" + "=" * 70)
    out("3. DOT PRODUCT, COVARIANCE, CORRELATION (hours vs marks)")
    out("=" * 70)
    out("Dot product = " + " + ".join(f"{a}*{b}" for a, b in zip(x, y)))
    out(f"            = {fmt(dot(x, y))}")
    my = mean(y)
    prods = [(a - m) * (b - my) for a, b in zip(x, y)]
    out(f"Mean marks  = {fmt(my)}")
    out("(x - mx)(y - my): " + ", ".join(f"{p:.4f}" for p in prods))
    out(f"Sample covariance = {fmt(sum(prods))} / {n - 1} = {fmt(covariance(x, y))}")
    r = correlation(x, y)
    out(f"Pearson r = cov / (sd_x * sd_y) = {fmt(covariance(x, y))} / "
        f"({fmt(std(x, True))} * {fmt(std(y, True))}) = {fmt(r)}")

    out("\nCross-check with NumPy:")
    checks = [
        ("mean", m, np.mean(x)),
        ("median", median(x), np.median(x)),
        ("pop variance", variance(x), np.var(x, ddof=0)),
        ("sample variance", variance(x, True), np.var(x, ddof=1)),
        ("sample std", std(x, True), np.std(x, ddof=1)),
        ("dot product", dot(x, y), np.dot(x, y)),
        ("covariance", covariance(x, y), np.cov(x, y, ddof=1)[0, 1]),
        ("correlation", r, np.corrcoef(x, y)[0, 1]),
    ]
    all_ok = True
    for name, mine, ref in checks:
        ok = math.isclose(mine, ref, rel_tol=1e-9)
        all_ok &= ok
        out(f"  {name:<16} mine={fmt(mine):>10}  numpy={fmt(ref):>10}  {'OK' if ok else 'MISMATCH'}")
    out(f"  -> {'all values match NumPy' if all_ok else 'SOME VALUES DIFFER'}")

    # ---- outlier test -----------------------------------------------------
    out("\n" + "=" * 70)
    out("4. OUTLIER TEST (Sun: 5.0 -> 25.0 hours)")
    out("=" * 70)
    out(f"{'statistic':<20}{'original':>12}{'with outlier':>15}{'change':>12}")
    rows = [
        ("mean", mean(x), mean(OUTLIER_HOURS)),
        ("median", median(x), median(OUTLIER_HOURS)),
        ("pop variance", variance(x), variance(OUTLIER_HOURS)),
        ("sample variance", variance(x, True), variance(OUTLIER_HOURS, True)),
        ("sample std", std(x, True), std(OUTLIER_HOURS, True)),
        ("correlation", r, correlation(OUTLIER_HOURS, y)),
    ]
    for name, a, b in rows:
        out(f"{name:<20}{a:>12.4f}{b:>15.4f}{b - a:>+12.4f}")

    # ---- constant vector test ---------------------------------------------
    out("\n" + "=" * 70)
    out("5. CONSTANT VECTOR TEST [5, 5, 5, 5, 5, 5, 5, 5]")
    out("=" * 70)
    out(f"mean = {fmt(mean(CONSTANT))}, median = {fmt(median(CONSTANT))}, "
        f"pop variance = {fmt(variance(CONSTANT))}, sample std = {fmt(std(CONSTANT, True))}")
    rc = correlation(CONSTANT, y)
    out("correlation(constant, marks) = "
        + ("undefined (std of constant vector is 0 -> division by zero avoided, returned None)"
           if rc is None else fmt(rc)))
    with np.errstate(invalid="ignore", divide="ignore"):
        np_rc = np.corrcoef(CONSTANT, y)[0, 1]
    out(f"NumPy np.corrcoef on the same input returns: {np_rc}  (nan, with a RuntimeWarning if not silenced)")

    # ---- gradient descent -------------------------------------------------
    out("\n" + "=" * 70)
    out("6. GRADIENT DESCENT  (model: marks = w*hours + b, loss = MSE, start w=b=0)")
    out("=" * 70)
    steps = 200
    runs = {}
    for lr in (0.01, 0.1):
        w, b, losses = gradient_descent(x, y, lr, steps)
        runs[lr] = losses
        out(f"\nlr = {lr}")
        for i in (0, 1, 2, 4, 9, 19, 49, 99, 199):
            if i < len(losses):
                out(f"  iteration {i + 1:>3}: loss = {losses[i]:.6g}")
        out(f"  final w = {w:.6g}, b = {b:.6g}, final loss = {losses[-1]:.6g}")
    slope, intercept = np.polyfit(x, y, 1)
    best = float(np.mean((slope * np.array(x) + intercept - np.array(y)) ** 2))
    out(f"\nClosed-form least-squares fit: w = {slope:.4f}, b = {intercept:.4f}, "
        f"minimum loss = {best:.4f}")
    xs = np.array(x)
    lmax = 2 * float(np.max(np.linalg.eigvalsh(
        np.array([[np.mean(xs ** 2), np.mean(xs)], [np.mean(xs), 1.0]]))))
    out(f"Largest curvature of the loss (Hessian eigenvalue) = {lmax:.4f}")
    out(f"GD is only stable when lr < 2 / {lmax:.4f} = {2 / lmax:.4f}")

    plot_losses(runs, best, os.path.join(OUT_DIR, "loss_vs_iteration.png"))
    out(f"\nSaved plot: output/loss_vs_iteration.png")
    out.close()


def plot_losses(runs, best, path):
    colors = {0.01: "#257de0", 0.1: "#f47230"}
    fig, ax = plt.subplots(figsize=(9, 5), dpi=120)
    for lr, losses in runs.items():
        it = np.arange(1, len(losses) + 1)
        ax.plot(it, losses, color=colors[lr], linewidth=2, label=f"lr = {lr}")
        ax.annotate(f"lr = {lr}", xy=(it[-1], losses[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#191919")
    ax.axhline(best, color="#999999", linewidth=1, linestyle="--")
    ax.annotate(f"best possible loss ({best:.1f})", xy=(1, best), xytext=(4, 4),
                textcoords="offset points", fontsize=8, color="#666666")
    ax.set_yscale("log")
    ax.set_xlabel("Iteration", color="#666666")
    ax.set_ylabel("MSE loss (log scale)", color="#666666")
    ax.set_title("Gradient descent loss: lr = 0.01 converges, lr = 0.1 diverges",
                 loc="left", fontsize=12, color="#191919", pad=12)
    ax.grid(True, axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#cccccc")
    ax.tick_params(colors="#666666")
    ax.set_ylim(bottom=1)
    ax.set_xlim(0, max(len(l) for l in runs.values()) + 6)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
