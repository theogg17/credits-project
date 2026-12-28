"""Portfolio-level diagnostics for the two model families."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def figure(tables):
    bands = tables["bands"]
    names = {"ExternalRiskEstimate": "External score",
             "MSinceMostRecentInqexcl7days": "Inquiry recency",
             "NetFractionRevolvingBurden": "Revolving utilization",
             "NumSatisfactoryTrades": "Satisfactory trades",
             "PercentTradesNeverDelq": "Never delinquent",
             "AverageMInFile": "Mean file age"}
    top = tables["shap"].iloc[:6, 0].rename(index=names).sort_values()
    navy, teal, orange = "#142f49", "#087f76", "#bc512c"
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    fig.subplots_adjust(left=.07, right=.96, bottom=.17, top=.72, wspace=.7)
    fig.text(.07, .9, "HELOC   /   Two ways to explain credit risk", color=navy,
             size=17, weight="bold")
    fig.text(.07, .835, "Same 1,974 test accounts   •   Higher points indicate lower risk",
             size=11, color=navy)
    a.set_title("Scorecard   /   90+ days past due", loc="left", color=navy, pad=12)
    a.plot(bands.points, bands.observed, "o-", color=teal, label="Observed")
    a.plot(bands.points, bands.predicted, "--", color=orange, label="Predicted")
    a.set(ylim=(0, 1), xlabel="Mean points per decile")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    a.legend(frameon=False)
    b.set_title("Boosting   /   Top six drivers", loc="left", color=navy, pad=12)
    b.barh(top.index, top.values, color=teal)
    b.set_xlabel("Mean absolute SHAP value (log-odds)")
    for ax, axis in [(a, "y"), (b, "x")]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=navy)
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e2e8ed")
    return fig
