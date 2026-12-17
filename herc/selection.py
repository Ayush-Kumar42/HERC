"""Cluster analysis and selection of the coins the trading agent works with."""

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from .data import folds
from .models import make_clustering, make_distance


def fold_clusters(train, distance, link):
    """Cluster one training window; returns ({label: [coins]}, distance matrix)."""
    distance_matrix = make_distance(distance).fit(train).distance_
    labels = make_clustering(link).fit(distance_matrix).labels_
    groups = {}
    for coin, label in zip(train.columns, labels):
        groups.setdefault(int(label), []).append(coin)
    return groups, distance_matrix


def rank_clusters(cfg, returns, distance, link):
    """Every cluster of every fold with its mean pairwise distance (tightest first)."""
    rows = []
    for fold, train_idx, _ in folds(cfg, returns):
        train = returns.iloc[train_idx]
        groups, dist = fold_clusters(train, distance, link)
        for label, members in groups.items():
            idx = [train.columns.get_loc(m) for m in members]
            sub = dist[np.ix_(idx, idx)]
            mean_dist = sub[np.triu_indices_from(sub, k=1)].mean() if len(members) > 1 else 0.0
            rows.append({"fold": fold, "cluster_id": label, "n_assets": len(members),
                         "avg_intra_dist": mean_dist, "members": members})
    return pd.DataFrame(rows).sort_values("avg_intra_dist", kind="stable").reset_index(drop=True)


def select_cluster(clusters, min_size):
    """The tightest cluster with at least ``min_size`` coins."""
    eligible = clusters[clusters.n_assets >= min_size]
    if eligible.empty:
        raise ValueError(f"No cluster has {min_size} or more coins")
    return eligible.iloc[0]


def price_similar_coins(cfg, long, coins):
    """Coins whose median price lies within ``price_band`` x of the group's median price."""
    subset = long[long[cfg.asset_column].isin(coins)]
    medians = subset.pivot(index=cfg.time_column, columns=cfg.asset_column, values=cfg.price_column).median()
    centre = medians.median()
    keep = medians[(medians >= centre / cfg.price_band) & (medians <= centre * cfg.price_band)]
    return sorted(keep.index), sorted(medians.index.difference(keep.index)), float(centre), medians


# --------------------------------------------------------------------------- gap statistic
def _dispersion(distance_matrix, labels):
    total = 0.0
    for label in np.unique(labels):
        idx = np.where(labels == label)[0]
        if len(idx) > 1:
            total += np.sum(distance_matrix[np.ix_(idx, idx)] ** 2) / (2.0 * len(idx))
    return total


def _ward_labels(distance_matrix, k):
    return fcluster(linkage(squareform(distance_matrix, checks=False), method="ward"), k, criterion="maxclust")


def gap_statistic(cfg, returns, distance="Pearson"):
    """Gap statistic for k = 1..gap_max_k against references with independently shuffled returns.

    Returns a DataFrame (k, gap, std_error) and the recommended k (maximum gap).
    """
    rng = np.random.default_rng(cfg.seed)
    observed = make_distance(distance).fit(returns).distance_
    references = [make_distance(distance).fit(returns.apply(lambda col: rng.permutation(col.values))).distance_
                  for _ in range(cfg.gap_refs)]
    max_k = min(cfg.gap_max_k, returns.shape[1])
    rows = []
    for k in range(1, max_k + 1):
        log_obs = np.log(_dispersion(observed, _ward_labels(observed, k)))
        log_refs = np.log([_dispersion(ref, _ward_labels(ref, k)) for ref in references])
        rows.append({"k": k, "gap": log_refs.mean() - log_obs,
                     "std_error": log_refs.std() * np.sqrt(1 + 1 / cfg.gap_refs)})
    table = pd.DataFrame(rows)
    return table, int(table.loc[table.gap.idxmax(), "k"])
