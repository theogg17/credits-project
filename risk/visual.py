"""Plot aggregate holdout diagnostics without exporting individual predictions."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(results):
    bands = results["deciles"]
    navy, teal, rust = "#142f49", "#087f76", "#b84a23"
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.7))
    fig.subplots_adjust(left=.07, right=.97, wspace=.32, top=.75, bottom=.18)
    fig.text(.065, .90, "HELOC   /   Risk separation and calibration",
             weight="bold", size=17, color=navy)
    fig.text(.065, .83, f"Held-out sample   •   {bands.n.sum():,} records   •   "
             "Each group contains about 10% of scored records", color=navy)
    left.bar(bands.index, bands.observed, color=[teal] * 9 + [rust], width=.78)
    left.set(xticks=bands.index, xlabel="Predicted risk decile   (low to high)",
             ylabel="Observed 90+ day delinquency")
    right.plot([0, 1], [0, 1], ls="--", color="#8795a1", label="Perfect calibration")
    right.plot(bands.predicted, bands.observed, "o-", color=teal, label="Sigmoid model")
    right.set(xlim=(0, 1), xlabel="Mean predicted risk", ylabel="Observed frequency")
    right.xaxis.set_major_formatter(PercentFormatter(1))
    right.legend(frameon=False, loc="upper left", fontsize=9)
    for ax in (left, right):
        ax.set_ylim(0, 1)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ed")
    return fig
