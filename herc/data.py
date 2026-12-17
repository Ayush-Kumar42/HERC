"""Loading the price panel and turning it into aligned returns."""

import warnings
from dataclasses import dataclass

import pandas as pd
from skfolio.model_selection import WalkForward
from skfolio.preprocessing import prices_to_returns


@dataclass
class MarketData:
    long: pd.DataFrame          # original long-format rows (one row per coin and timestamp)
    prices: pd.DataFrame        # wide: timestamps x coins (all coins, NaN where not trading)
    returns: pd.DataFrame       # aligned returns of the coins kept for the study
    dropped: list               # coins removed by the coverage filter


def load_market_data(cfg) -> MarketData:
    long = pd.read_csv(cfg.path(cfg.prices_file), parse_dates=[cfg.time_column])
    prices = long.pivot(index=cfg.time_column, columns=cfg.asset_column, values=cfg.price_column)

    coverage = prices.notna().mean()
    kept = coverage[coverage >= cfg.min_coverage].index
    dropped = sorted(set(prices.columns) - set(kept))
    returns = prices_to_returns(prices[kept]).dropna()

    if len(returns) < len(prices) * 0.25:
        warnings.warn(
            f"Only {len(returns):,} of {len(prices):,} timestamps have prices for every kept coin "
            f"({returns.index.min()} -> {returns.index.max()}). Short-history coins limit the sample; "
            f"raise min_coverage (e.g. 0.9) to drop them.",
            stacklevel=2,
        )
    return MarketData(long=long, prices=prices, returns=returns, dropped=dropped)


def walk_forward(cfg):
    return WalkForward(train_size=cfg.train_size, test_size=cfg.test_size)


def folds(cfg, returns):
    """(fold number starting at 1, train index, test index), capped by ``cfg.max_folds``."""
    for fold, (train_idx, test_idx) in enumerate(walk_forward(cfg).split(returns), start=1):
        if cfg.max_folds and fold > cfg.max_folds:
            return
        yield fold, train_idx, test_idx
