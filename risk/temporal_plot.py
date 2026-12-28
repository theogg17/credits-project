"""Render the aggregate SBA evaluation. No row-level inputs needed."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter


def plot(root=Path("reports/m9")):
    df = pd.read_csv(root / "annual.csv")
    frozen, refit = [df[df.model == name] for name in ["Frozen", "Refit"]]
    navy, teal, orange = "#132e43", "#007c70", "#b54c20"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    fig.subplots_adjust(top=0.71, bottom=0.19, left=0.075, right=0.97, wspace=0.32)
    fig.text(
        0.055,
        0.90,
        "SBA 7(a)   /   Ranking improved while probability estimates overshot",
        size=15,
        weight="bold",
        color=navy,
    )
    fig.text(
        0.055,
        0.83,
        "160,385 funded loans   •   Recorded charge-offs within 24 months   •   U.S. fiscal years",
        size=10.5,
        color=navy,
    )
    xx = np.arange(len(frozen))
    left.set_title("ROC AUC by funding year", loc="left", pad=10, color=navy)
    for model, color in [(frozen, navy), (refit, teal)]:
        left.plot(xx, model.auc, "o-", color=color, lw=2.5)
        for i, v in enumerate(model.auc):
            if i or color == teal:
                left.text(
                    i,
                    v + (0.0019 if color == teal else -0.0036),
                    f"{v:.3f}",
                    ha="center",
                    color=color,
                    fontsize=10,
                )
    left.set(xlim=(-0.3, 2.3), ylim=(0.705, 0.745))
    right.set_title("Mean predicted and observed risk", loc="left", pad=10, color=navy)
    for i, (values, color, label) in enumerate(
        [
            (frozen.predicted, navy, "Frozen"),
            (refit.predicted, teal, "Annual refit"),
            (refit.observed, orange, "Observed"),
        ]
    ):
        bars = right.bar(xx + (i - 1) * 0.26, values, width=0.24, color=color, label=label)
        right.bar_label(bars, labels=[f"{v:.2%}" for v in values], fontsize=8, padding=3)
    right.set_ylim(0, 0.0118)
    right.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
    for ax in (left, right):
        ax.set_xticks(xx, [f"FY{y}" for y in refit.fy])
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6, colors=navy)
        ax.grid(axis="y", color="#dde7eb")
    fig.legend(loc="lower center", ncol=3, frameon=False)
    return fig


if __name__ == "__main__":
    plot().savefig("reports/m9/temporal.png", dpi=150, bbox_inches="tight")
