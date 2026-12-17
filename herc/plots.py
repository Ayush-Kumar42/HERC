"""Figures for a HERC run. Each function returns a matplotlib Figure."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402

from .models import EQUAL_WEIGHTED  # noqa: E402


def search_overview(scores, summary, objective):
    herc = scores[scores.combination != EQUAL_WEIGHTED]
    fig = plt.figure(figsize=(20, 14))
    grid = fig.add_gridspec(3, 3, hspace=0.4, wspace=0.3)

    ax = fig.add_subplot(grid[0, :2])
    top = summary.head(15)
    ax.barh(top.index, top[objective], color=["green" if c == EQUAL_WEIGHTED else "steelblue" for c in top.index])
    ax.invert_yaxis()
    ax.set_title("Top 15 combinations")
    ax.grid(axis="x", alpha=0.3)

    pairs = [("risk_measure", "distance_metric"), ("linkage_method", "distance_metric"),
             ("linkage_method", "risk_measure")]
    for cell, (rows, cols) in zip([grid[0, 2], grid[1, 0], grid[1, 1]], pairs):
        ax = fig.add_subplot(cell)
        sns.heatmap(herc.pivot_table(values=objective, index=rows, columns=cols),
                    annot=True, fmt=".3f", cmap="RdYlGn", ax=ax)
        ax.set_title(f"{rows} x {cols}")

    for cell, by in zip([grid[1, 2], grid[2, 0], grid[2, 1]], ["distance_metric", "risk_measure", "linkage_method"]):
        ax = fig.add_subplot(cell)
        herc.boxplot(column=objective, by=by, ax=ax, rot=30)
        ax.set_title(f"By {by}")
        ax.set_xlabel("")

    ax = fig.add_subplot(grid[2, 2])
    means = {k: herc.groupby(k)[objective].mean() for k in ["distance_metric", "risk_measure", "linkage_method"]}
    for name, series in means.items():
        ax.bar([f"{name.split('_')[0]}:{v}" for v in series.index], series.values, label=name)
    ax.tick_params(axis="x", rotation=60)
    ax.set_title("Average by component")
    ax.grid(axis="y", alpha=0.3)
    # set last: pandas' grouped boxplot overwrites the figure title
    fig.suptitle(f"HERC configuration search ({objective}, out-of-sample)", fontsize=16, fontweight="bold")
    return fig


def gap_plot(gap_table, best_k):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    ax1.errorbar(gap_table.k, gap_table.gap, yerr=gap_table.std_error, marker="o", capsize=5)
    ax1.axvline(best_k, color="red", linestyle="--", label=f"Optimal k = {best_k}")
    ax1.set(xlabel="Number of clusters k", ylabel="Gap(k)", title="Gap statistic", xticks=gap_table.k)
    ax1.legend()
    ax1.grid(alpha=0.3)
    ax2.plot(gap_table.k[1:], np.diff(gap_table.gap), marker="s", color="darkgreen")
    ax2.axhline(0, color="gray", linestyle=":")
    ax2.set(xlabel="Number of clusters k", ylabel="Gap(k) - Gap(k-1)", title="Gap changes", xticks=gap_table.k)
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def asset_ranking(ranking, weights, combination):
    fig = plt.figure(figsize=(18, 12))
    grid = fig.add_gridspec(2, 3, hspace=0.4, wspace=0.3)
    fig.suptitle(f"Asset selection: {combination}", fontsize=16, fontweight="bold")

    ax = fig.add_subplot(grid[0, :2])
    top = ranking.head(15)
    ax.barh(top.index, top.mean_weight, color=plt.cm.viridis(np.linspace(0, 1, len(top))))
    ax.invert_yaxis()
    ax.set_title("Top 15 assets by mean weight")
    ax.grid(axis="x", alpha=0.3)

    ax = fig.add_subplot(grid[0, 2])
    ax.scatter(ranking.std_weight, ranking.mean_weight, alpha=0.6)
    for asset in ranking.head(10).index:
        ax.annotate(asset, (ranking.loc[asset, "std_weight"], ranking.loc[asset, "mean_weight"]), fontsize=7)
    ax.set(xlabel="Weight std", ylabel="Mean weight", title="Weight consistency")

    ax = fig.add_subplot(grid[1, :])
    sns.heatmap(weights.loc[ranking.head(20).index], cmap="YlOrRd", annot=weights.shape[1] <= 20,
                fmt=".3f", ax=ax, linewidths=0.5)
    ax.set_title("Weights across folds (top 20)")
    return fig


def cluster_ranking(clusters, selected):
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = np.where(clusters.n_assets >= 3, "steelblue", "lightgray")
    ax.scatter(clusters.n_assets, clusters.avg_intra_dist, c=colors, alpha=0.7)
    ax.scatter([selected.n_assets], [selected.avg_intra_dist], color="red", s=120,
               label=f"selected: fold {selected.fold}, cluster {selected.cluster_id}")
    ax.set(xlabel="Coins in cluster", ylabel="Mean intra-cluster distance",
           title="Clusters across folds (lower = tighter)")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig
