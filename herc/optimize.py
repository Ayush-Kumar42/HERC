"""Hyper-parameter search: every distance x risk measure x linkage, scored walk-forward."""

from itertools import product

import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from .data import folds
from .models import EQUAL_WEIGHTED, combination_name, make_model

METRICS = {"cvar": "cvar", "sharpe": "annualized_sharpe_ratio", "return": "annualized_mean",
           "volatility": "annualized_standard_deviation"}


def candidate_combinations(cfg):
    combos = [combination_name(d, r, l) for d, r, l in product(cfg.distances, cfg.risk_measures, cfg.linkages)]
    if cfg.include_equal_weighted:
        combos.append(EQUAL_WEIGHTED)
    return combos


def score_combination(combination, cfg, returns):
    """In-sample and out-of-sample portfolio metrics for every fold of one combination."""
    rows = []
    for fold, train_idx, test_idx in folds(cfg, returns):
        model = make_model(combination).fit(returns.iloc[train_idx])
        row = {"combination": combination, "fold": fold}
        if combination != EQUAL_WEIGHTED:
            row["distance_metric"], row["risk_measure"], row["linkage_method"] = combination.split("+")
        for split, idx in (("train", train_idx), ("test", test_idx)):
            portfolio = model.predict(returns.iloc[idx])
            row.update({f"{split}_{name}": getattr(portfolio, attr) for name, attr in METRICS.items()})
        rows.append(row)
    return rows


def run_search(cfg, returns):
    """Return (per-fold scores, per-combination summary sorted by the objective, best combination)."""
    combos = candidate_combinations(cfg)
    results = Parallel(n_jobs=cfg.n_jobs)(delayed(score_combination)(c, cfg, returns) for c in combos)
    scores = pd.DataFrame([row for rows in results for row in rows])

    metric_cols = [f"{s}_{m}" for s in ("test", "train") for m in METRICS]
    summary = (scores.groupby("combination")[metric_cols].mean()
               .sort_values(cfg.objective, ascending=False))
    summary.insert(0, "rank", range(1, len(summary) + 1))

    herc_only = summary.drop(index=EQUAL_WEIGHTED, errors="ignore")
    best = herc_only.index[0]
    return scores, summary, best


def compare_with_baseline(scores, best, objective):
    """Paired t-test of the best combination against equal weighting, fold by fold."""
    if EQUAL_WEIGHTED not in set(scores.combination):
        return None
    a = scores.loc[scores.combination == best].sort_values("fold")[objective].to_numpy()
    b = scores.loc[scores.combination == EQUAL_WEIGHTED].sort_values("fold")[objective].to_numpy()
    t_stat, p_value = stats.ttest_rel(a, b) if len(a) > 1 else (float("nan"), float("nan"))
    return {"best": best, "best_mean": float(a.mean()), "equal_weighted_mean": float(b.mean()),
            "t_stat": float(t_stat), "p_value": float(p_value), "significant_5pct": bool(p_value < 0.05)}


def component_effects(scores, objective):
    """Mean objective per value of each component (averaged over the other components)."""
    herc = scores[scores.combination != EQUAL_WEIGHTED]
    return {col: herc.groupby(col)[objective].mean().sort_values(ascending=False).round(6).to_dict()
            for col in ("distance_metric", "risk_measure", "linkage_method")}
