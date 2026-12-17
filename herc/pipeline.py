"""The HERC stages. Each one takes the config, the loaded data and a RunStore, and saves its own outputs."""


from . import plots
from .config import display_path
from .optimize import compare_with_baseline, component_effects, run_search
from .ranking import rank_assets, walk_forward_weights
from .selection import gap_statistic, price_similar_coins, rank_clusters, select_cluster


def log(message):
    print(message, flush=True)


def stage_optimize(cfg, data, store):
    """Hyper-parameter search over distance x risk measure x linkage (+ equal-weighted baseline)."""
    log("[optimize] scoring configurations walk-forward ...")
    scores, summary, best = run_search(cfg, data.returns)
    baseline = compare_with_baseline(scores, best, cfg.objective)
    effects = component_effects(scores, cfg.objective)

    store.write_csv("search_fold_scores.csv", scores, index=False)
    store.write_csv("search_summary.csv", summary.round(6))
    store.write_json("search_component_effects.json", effects)
    if cfg.make_plots:
        store.save_figure("search_overview.png", plots.search_overview(scores, summary, cfg.objective))

    store.record(best_combination=best, best_test_sharpe=round(float(summary.loc[best, "test_sharpe"]), 6),
                 n_combinations=len(summary), baseline_comparison=baseline, component_effects=effects)
    log(f"[optimize] best: {best} (mean {cfg.objective} {summary.loc[best, cfg.objective]:.4f})")
    if baseline:
        log(f"[optimize] vs equal weighted: t={baseline['t_stat']:.3f}, p={baseline['p_value']:.4f}")
    return best


def stage_select(cfg, data, store, best=None, export=False):
    """Tightest multi-coin cluster, then the price-similarity filter; optionally export datasets."""
    distance, link = cfg.selection_distance, cfg.selection_linkage
    if cfg.selection_use_best and best and "+" in best:
        distance, _, link = best.split("+")
    log(f"[select] ranking clusters ({distance} distance, {link} linkage) ...")
    clusters = rank_clusters(cfg, data.returns, distance, link)
    chosen = select_cluster(clusters, cfg.min_cluster_size)
    coins = sorted(chosen.members)
    similar, removed, centre, medians = price_similar_coins(cfg, data.long, coins)

    store.write_csv("clusters_ranked.csv", clusters.assign(members=clusters.members.map(" ".join)), index=False)
    store.write_csv("selected_cluster_median_prices.csv", medians.rename("median_price").to_frame())
    if cfg.make_plots:
        store.save_figure("clusters_ranked.png", plots.cluster_ranking(clusters, chosen))

    store.record(selection_method=f"{distance}+{link}", selected_fold=int(chosen.fold),
                 selected_cluster_id=int(chosen.cluster_id),
                 selected_avg_intra_dist=float(chosen.avg_intra_dist), selected_coins=coins,
                 price_band=cfg.price_band, cluster_median_price=centre,
                 price_similar_coins=similar, price_removed_coins=removed)
    log(f"[select] cluster of {len(coins)} coins (fold {chosen.fold}): {', '.join(coins)}")
    log(f"[select] price-similar ({len(similar)}): {', '.join(similar)}")

    if export:
        export_datasets(cfg, data, coins, similar, store)
    return coins, similar


def export_datasets(cfg, data, coins, similar, store):
    """Write the datasets the training notebook and the backend read."""
    out = cfg.path(cfg.export_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = data.long[cfg.asset_column]
    cluster_path = out / "best_cluster_data.csv"
    similar_path = out / "best_cluster_similar_price.zip"
    data.long[rows.isin(coins)].to_csv(cluster_path, index=False)
    data.long[rows.isin(similar)].to_csv(similar_path, index=False, compression={
        "method": "zip", "archive_name": "best_cluster_similar_price.csv"})
    store.record(exported=[display_path(cluster_path), display_path(similar_path)])
    log(f"[select] exported {display_path(cluster_path)} and {display_path(similar_path)}")


def stage_rank(cfg, data, store, combination):
    """Walk-forward weights with ``combination`` and the resulting asset ranking."""
    log(f"[rank] walk-forward weights with {combination} ...")
    weights, assignments, fold_summary = walk_forward_weights(cfg, data.returns, combination)
    ranking = rank_assets(weights, cfg.consistency_threshold)

    store.write_csv("weights_by_fold.csv", weights)
    store.write_csv("cluster_assignments.csv", assignments, index=False)
    store.write_csv("fold_summary.csv", fold_summary, index=False)
    store.write_csv("asset_ranking.csv", ranking)
    if cfg.make_plots:
        store.save_figure("asset_ranking.png", plots.asset_ranking(ranking, weights, combination))

    store.record(ranking_combination=combination, folds=int(weights.shape[1]),
                 top_assets=ranking.head(5).mean_weight.round(4).to_dict(),
                 consistent_assets=list(ranking.index[ranking.consistent]))
    log(f"[rank] top: {', '.join(f'{a} {w:.2%}' for a, w in ranking.head(5).mean_weight.items())}")
    return ranking


def stage_gap(cfg, data, store):
    """How many clusters does the return structure support?"""
    log(f"[gap] gap statistic, k = 1..{cfg.gap_max_k}, {cfg.gap_refs} references ...")
    table, best_k = gap_statistic(cfg, data.returns)
    store.write_csv("gap_statistic.csv", table, index=False)
    if cfg.make_plots:
        store.save_figure("gap_statistic.png", plots.gap_plot(table, best_k))
    store.record(gap_optimal_k=best_k)
    log(f"[gap] optimal k = {best_k}")
    return best_k
