"""Regenerate the M5 figure from the aggregate experiment log."""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def figure(folder=Path("reports/m5")):
    trials = pd.read_csv(folder / "trials.csv")
    delta = pd.read_csv(folder / "paired_loss.csv").set_index("model").drop("Scorecard")
    navy, teal, rust = "#142f49", "#087f76", "#b84a23"
    colors = {"XGBoost": teal, "LightGBM": rust, "Boost 7": navy}
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.4))
    fig.subplots_adjust(left=.075, right=.96, top=.72, bottom=.18, wspace=.43)
    fig.text(.07, .91, "HELOC   /   Does tuning improve probability estimates?",
             weight="bold", size=16, color=navy)
    fig.text(.07, .83, "Lower loss is better   •   Right panel shows paired 95% bootstrap intervals",
             size=11, color=navy)
    for name, rows in trials[trials.stage == "final"].groupby("model"):
        a.step(rows.trial + 1, rows.log_loss.cummin(), where="post", lw=2.3,
               label=name, color=colors[name])
    a.axvline(6.5, ls=":", color="#96a2ac")
    a.set(xticks=[1, 4, 7, 10, 13, 16], xlabel="Trial number", ylabel="Best mean log loss so far")
    a.set_title("Final search   /   Training folds", loc="left", color=navy, pad=10)
    a.legend(frameon=False, fontsize=9)
    b.axvline(0, ls="--", color="#96a2ac")
    for i, (name, row) in enumerate(delta.iterrows()):
        b.plot([row.low, row.high], [i, i], color=colors[name], lw=2)
        b.plot(row.delta, i, "o", color=colors[name], ms=7)
    b.set(yticks=range(len(delta)), yticklabels=delta.index, ylim=(-.6, 2.6),
          xlabel="Log loss minus scorecard log loss")
    b.set_title("Test   /   Change vs. scorecard", loc="left", color=navy, pad=10)
    b.locator_params(axis="x", nbins=5)
    for ax in (a, b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e8ed")
    return fig


if __name__ == "__main__":
    figure().savefig("reports/m5/tuning.png", dpi=150, bbox_inches="tight")
