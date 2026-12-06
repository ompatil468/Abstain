"""Figures for the report.

Every chart here is also printed as a table by the CLI. That is deliberate: three
of the categorical hues sit below 3:1 contrast on the chart surface, so the numbers
must be legible without relying on colour, and line dash patterns carry series
identity as a second channel for colour-vision-deficient and greyscale readers.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

__all__ = [
    "operating_points",
    "plot_risk_coverage",
    "plot_guarantee_price",
    "plot_drift",
    "SERIES",
]

# Validated categorical order (adjacent-pair CVD dE 9.1, normal-vision 19.6 on
# surface #fcfcfb). Assigned in fixed order, never cycled.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
DASHES = ["-", "--", "-.", (0, (4, 1, 1, 1)), ":", (0, (6, 2))]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def _style(ax, *, xlabel: str, ylabel: str, title: str = "") -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, axis="y")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=INK_2, fontsize=10)
    ax.set_ylabel(ylabel, color=INK_2, fontsize=10)
    if title:
        ax.set_title(title, color=INK, fontsize=12, loc="left", pad=12)


def _percent_axes(ax) -> None:
    from matplotlib.ticker import FuncFormatter

    fmt = FuncFormatter(lambda v, _: f"{v:.0%}")
    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)


def _figure(width=7.5, height=4.6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # ABSTAIN_FIG_DPI raises the resolution for figures bound for video or print
    dpi = int(os.environ.get("ABSTAIN_FIG_DPI", "160"))
    fig, ax = plt.subplots(figsize=(width, height), dpi=dpi)
    fig.patch.set_facecolor(SURFACE)
    return fig, ax


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, facecolor=SURFACE, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


def operating_points(scores, losses, *, min_answered: int = 30):
    """Coverage and risk at every threshold the score can actually express.

    A threshold cannot split a tie, so a score that takes few distinct values has
    few operating points -- and the first of them may already be half the dataset.
    Points with fewer than `min_answered` answers are dropped: their risk is two or
    three errors divided by a handful, and drawing it invites reading noise.
    """
    scores = np.asarray(scores, dtype=float)
    losses = np.asarray(losses, dtype=float)
    order = np.argsort(scores, kind="stable")
    sorted_scores, sorted_losses = scores[order], losses[order]
    # last index of each run of equal scores
    ends = np.flatnonzero(np.r_[sorted_scores[1:] != sorted_scores[:-1], True])
    answered = ends + 1
    risk = np.cumsum(sorted_losses)[ends] / answered
    keep = answered >= min_answered
    return answered[keep] / scores.size, risk[keep], int(ends.size)


def plot_risk_coverage(
    scores_by_label: dict[str, np.ndarray],
    losses,
    path,
    *,
    title: str = "",
    alpha: float | None = None,
    discrete_at_most: int = 60,
):
    """Selective risk against coverage, one series per scorer.

    Reads lower-is-better: a good score keeps risk low as coverage grows. Scores
    with only a few dozen distinct values are drawn as the points they can actually
    reach, joined by a thin line; continuous scores as a curve. Where a series
    *starts* is part of the result -- a score whose first point sits at 50%
    coverage cannot be asked to answer only its most certain 20%.

    At most six series, in fixed palette order. Callers choose which.
    """
    if len(scores_by_label) > len(SERIES):
        raise ValueError(
            f"{len(scores_by_label)} series requested but the palette validates "
            f"{len(SERIES)}; choose which to show rather than cycling colours"
        )
    fig, ax = _figure(width=8.6, height=4.6)
    losses = np.asarray(losses, dtype=float)
    base_error = float(losses.mean())

    for i, (label, scores) in enumerate(scores_by_label.items()):
        coverage, risk, n_distinct = operating_points(scores, losses)
        discrete = n_distinct <= discrete_at_most
        ax.plot(
            coverage,
            risk,
            color=SERIES[i],
            linestyle=DASHES[i],
            linewidth=1.2 if discrete else 2.0,
            marker="o" if discrete else None,
            markersize=6,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label=f"{label}  ({n_distinct} values)" if discrete else label,
            zorder=3 + i,
        )

    ax.axhline(base_error, color=MUTED, linestyle=(0, (1, 2)), linewidth=1.1)
    ax.annotate(
        f"answer everything: {base_error:.1%} wrong",
        xy=(0.01, base_error),
        xytext=(0.01, base_error + 0.004),
        color=MUTED,
        fontsize=9,
    )
    if alpha is not None:
        ax.axhline(alpha, color=INK_2, linestyle=(0, (2, 2)), linewidth=1.2)
        ax.annotate(
            f"target {alpha:.0%}", xy=(0.01, alpha), xytext=(0.01, alpha + 0.004),
            color=INK_2, fontsize=9,
        )

    _style(
        ax,
        xlabel="coverage - fraction of questions answered",
        ylabel="error rate among answered",
        title=title,
    )
    _percent_axes(ax)
    ax.set_xlim(0, 1.005)
    ax.set_ylim(0, base_error * 1.28)
    ax.legend(
        frameon=False,
        fontsize=9,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        labelcolor=INK_2,
        handlelength=2.6,
        borderaxespad=0.0,
    )
    return _save(fig, path)


def plot_guarantee_price(sweeps, path, *, dataset: str = ""):
    """Certified coverage against the risk target, beside the in-sample ceiling.

    The gap between the two lines is the price of insisting on a guarantee rather
    than reporting the best threshold the calibration data happened to support.
    """
    fig, ax = _figure(width=7.0, height=4.4)
    alphas = [s["alpha"] for s in sweeps]
    ax.plot(
        alphas,
        [s["certified_coverage"] for s in sweeps],
        color=SERIES[0],
        linewidth=2.0,
        marker="o",
        markersize=7,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        label="certified (held-out)",
    )
    ax.plot(
        alphas,
        [s["oracle_coverage"] for s in sweeps],
        color=SERIES[1],
        linestyle="--",
        linewidth=2.0,
        marker="s",
        markersize=7,
        markeredgecolor=SURFACE,
        markeredgewidth=1.5,
        label="in-sample ceiling (no guarantee)",
    )
    _style(
        ax,
        xlabel="risk target alpha",
        ylabel="coverage achieved",
        title=f"{dataset}: the price of a guarantee".strip(": "),
    )
    _percent_axes(ax)
    ax.set_xticks(alphas)
    ax.set_xticklabels([f"{a:.1%}".replace(".0%", "%") for a in alphas])
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, fontsize=9, loc="lower right", labelcolor=INK_2)
    return _save(fig, path)


def plot_drift(history, path, *, alpha: float, shift_at: int | None = None, window: int = 100):
    """Trailing-window risk for a frozen threshold versus an adaptive one.

    A trailing window rather than a cumulative average, so the jump at the shift is
    drawn at its real size instead of diluted by the questions answered before it.
    """
    fig, ax = _figure(width=7.5, height=4.2)
    steps = np.arange(1, len(history["fixed"]) + 1)
    for i, (label, series) in enumerate(
        [("frozen threshold", history["fixed"]), ("adaptive threshold", history["adaptive"])]
    ):
        ax.plot(
            steps,
            series,
            color=SERIES[i],
            linestyle=DASHES[i],
            linewidth=2.0,
            label=label,
        )
    ax.axhline(alpha, color=INK_2, linestyle=(0, (2, 2)), linewidth=1.2)
    ax.annotate(
        f"promised: at most {alpha:.1%}".replace(".0%", "%"),
        xy=(steps[-1], alpha),
        xytext=(steps[-1], alpha - 0.004),
        color=INK_2,
        fontsize=9,
        ha="right",
        va="top",
    )
    if shift_at:
        ax.axvline(shift_at, color=MUTED, linewidth=1.1, linestyle=(0, (1, 2)))
        ax.annotate(
            "distribution shifts",
            xy=(shift_at, ax.get_ylim()[1]),
            xytext=(shift_at + len(steps) * 0.01, ax.get_ylim()[1] * 0.94),
            color=MUTED,
            fontsize=9,
        )
    _style(
        ax,
        xlabel="questions seen",
        ylabel=f"error rate over the last {window} answers",
        title="A certificate expires when the traffic changes",
    )
    from matplotlib.ticker import FuncFormatter

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}"))
    ax.legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK_2)
    return _save(fig, path)
