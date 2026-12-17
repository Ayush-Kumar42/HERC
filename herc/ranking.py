"""Walk-forward HERC weights with a chosen configuration, and the asset ranking built from them."""

import pandas as pd

from .data import folds
from .models import make_model


def walk_forward_weights(cfg, returns, combination):
    """Per-fold weights (assets x folds), cluster assignments, and a per-fold summary."""
    weights, assignments, summary = [], [], []
    for fold, train_idx, _ in folds(cfg, returns):
        train = returns.iloc[train_idx]
        model = make_model(combination).fit(train)
        w = pd.Series(model.weights_, index=train.columns, name=f"Fold_{fold}")
        weights.append(w)

        labels = model.hierarchical_clustering_estimator_.labels_
        for asset, label, weight in zip(train.columns, labels, model.weights_):
            assignments.append({"fold": fold, "asset": asset, "cluster": int(label), "weight": weight})

        portfolio = model.predict(train)
        sizes = pd.Series(labels).value_counts().sort_index()
        top = w.sort_values(ascending=False).head(3)
        summary.append({
            "fold": fold,
            "train_start": train.index[0], "train_end": train.index[-1],
            "num_clusters": len(sizes),
            "cluster_sizes": ", ".join(f"C{c}:{n}" for c, n in sizes.items()),
            "top_3_assets": ", ".join(f"{a}({v:.2%})" for a, v in top.items()),
            "in_sample_cvar": portfolio.cvar,
            "in_sample_sharpe": portfolio.annualized_sharpe_ratio,
        })
    return pd.concat(weights, axis=1), pd.DataFrame(assignments), pd.DataFrame(summary)


def rank_assets(weights, consistency_threshold):
    """Aggregate fold weights into a ranking (highest mean weight first)."""
    n_folds = weights.shape[1]
    ranking = pd.DataFrame({
        "mean_weight": weights.mean(axis=1),
        "median_weight": weights.median(axis=1),
        "std_weight": weights.std(axis=1),
        "min_weight": weights.min(axis=1),
        "max_weight": weights.max(axis=1),
        "folds_selected": (weights > 0).sum(axis=1),
    }).sort_values("mean_weight", ascending=False)
    ranking["consistency_score"] = ranking.mean_weight / (ranking.std_weight.fillna(0) + 1e-4)
    ranking["consistent"] = ranking.folds_selected >= consistency_threshold * n_folds
    ranking.index.name = "asset"
    return ranking
