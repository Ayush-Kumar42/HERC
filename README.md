# HERC: crypto asset selection with Hierarchical Equal Risk Contribution

A command-line pipeline that decides **which coins a trading agent should trade**. It runs
HERC portfolio optimisation ([skfolio](https://skfolio.org)) walk-forward over a universe of
crypto pairs, searches the HERC hyper-parameters, selects the tightest cluster of coins, and
stores every result of every run.

It is the asset-selection stage of a deep-reinforcement-learning trading project: the coins it
selects are the dataset the PPO trading agent is trained and backtested on.

**Results of the stored runs: [results/README.md](results/README.md)**

---

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Put the input file at `data/merged_crypto_data.csv` (see [data/README.md](data/README.md)).
Data files are not committed.

## Usage

```bash
python -m herc run                                   # everything, default settings (≈20 s)
python -m herc run --config configs/full_history.json
python -m herc optimize                              # hyper-parameter search only
python -m herc select --export                       # cluster selection + write the selected datasets
python -m herc rank --combination Spearman+CDaR+Ward # weights and ranking for one configuration
python -m herc gap                                   # gap statistic only
python -m herc report                                # rebuild results/README.md
python -m herc run --config configs/quick_check.json # smoke test (3 folds, no plots)
```

Command-line flags override the config file: `--min-coverage`, `--train-size`, `--test-size`,
`--max-folds`, `--n-jobs`, `--objective`, `--price-band`, `--prices-file`, `--results-dir`,
`--no-plots`.

## Pipeline

```mermaid
flowchart LR
    P[data/merged_crypto_data.csv] --> R[aligned returns<br/>coverage filter]
    R --> O[optimize<br/>distance × risk × linkage<br/>vs equal weight]
    R --> S[select<br/>tightest cluster → price band]
    O -->|best combination| K[rank<br/>walk-forward weights]
    R --> G[gap statistic]
    S -->|--export| D[exports/<br/>best_cluster_data.csv<br/>best_cluster_similar_price.zip]
    O & S & K & G --> X[results/&lt;run id&gt;/]
```

| Stage | What it does | Main outputs |
|---|---|---|
| **data** | pivots prices to timestamps × coins, drops coins below `min_coverage`, keeps timestamps where every remaining coin trades, converts to returns | sample size and dropped coins in `summary.json` |
| **optimize** | scores every `distance × risk measure × linkage` HERC (default 3 × 3 × 4 = 36) plus an equal-weighted baseline on every walk-forward fold, in-sample and out-of-sample; ranks by `objective` (mean out-of-sample Sharpe); paired t-test of the winner against equal weighting | `search_fold_scores.csv`, `search_summary.csv`, `search_component_effects.json`, `figures/search_overview.png` |
| **select** | clusters every training window (Pearson + Ward by default), ranks all clusters by mean intra-cluster distance, takes the tightest with ≥ `min_cluster_size` coins, then keeps coins whose median price is within `price_band`× of the cluster median | `clusters_ranked.csv`, `selected_cluster_median_prices.csv`, `figures/clusters_ranked.png` |
| **rank** | walk-forward HERC weights with the winning (or given) configuration; per-asset mean/median/std weight, folds selected, consistency score | `weights_by_fold.csv`, `cluster_assignments.csv`, `fold_summary.csv`, `asset_ranking.csv`, `figures/asset_ranking.png` |
| **gap** | gap statistic for k = 1..`gap_max_k` against references with each coin's returns shuffled independently | `gap_statistic.csv`, `figures/gap_statistic.png` |

`--export` writes the selected coins' rows to `exports/` (git-ignored): `best_cluster_data.csv`
(the whole cluster) and `best_cluster_similar_price.zip` (the price-similar subset).

## Repository layout

```
herc/                   # the package (python -m herc)
│   config.py           #   HercConfig: every setting, loadable from JSON
│   data.py             #   load prices, coverage filter, walk-forward folds
│   models.py           #   HERC / equal-weight factories by name
│   optimize.py         #   hyper-parameter search, baseline t-test, component effects
│   selection.py        #   cluster ranking, selection, price filter, gap statistic
│   ranking.py          #   walk-forward weights and asset ranking
│   plots.py            #   figures
│   results.py          #   per-run result folders + runs.csv index
│   report.py           #   results/README.md generator
│   cli.py              #   command line
configs/                # ready-made run configurations
results/                # stored runs + README.md (committed)
data/                   # input data (git-ignored)
exports/                # datasets written by --export (git-ignored)
```

## Configuration

All fields live in [`herc/config.py`](herc/config.py) (`HercConfig`); a JSON file may set any
subset. Relative paths are relative to the repository root.

| File | Purpose |
|---|---|
| [`configs/original_study.json`](configs/original_study.json) | settings of the original study (same as the defaults) |
| [`configs/full_history.json`](configs/full_history.json) | `min_coverage: 0.9`: drops late-listed coins so ~19 months of data are used |
| [`configs/quick_check.json`](configs/quick_check.json) | 3 folds, small grid, no plots: a smoke test |

Available names: distances `Pearson`, `Spearman`, `Kendall`; risk measures `CVaR`, `CDaR`,
`Std Dev`, `Variance`, `MAD`, `Max Drawdown`; linkages `Single`, `Complete`, `Average`, `Ward`.

## Stored results

Every run writes `results/<YYYYMMDD_HHMMSS>_<command>/` with `config.json` (exact settings),
`summary.json` (headline numbers), the CSV tables and figures, and appends a line to
`results/runs.csv`. `python -m herc report` turns the stored runs into
[results/README.md](results/README.md).

## Things to know

- **The default sample is only ~10 days.** With `min_coverage: 0`, a timestamp is kept only if
  all 30 coins have a price. CTRY started trading on 2025-07-18, so just 1,018 returns remain
  (12 walk-forward folds) out of 55,000. The pipeline warns about this. `full_history.json` keeps
  13 coins over 2024-01 → 2025-07 (916 folds). It chooses a different configuration and cluster,
  and in neither setting does the best HERC beat equal weighting significantly.
- **Reproducibility.** With the default settings the pipeline reproduces the original study
  (same 19-coin cluster, same 4 price-similar coins, same winning configuration and top-ranked
  assets). CVaR and Std Dev scores are bit-identical. CDaR scores differ slightly because CDaR's
  implementation changed between skfolio versions.
- **Annualisation.** skfolio annualises with 252 periods, which assumes daily data. On 15-minute
  bars the absolute Sharpe and return figures are not true annual values, but rankings between
  configurations are unaffected.
- Walk-forward windows are in bars: `train_size: 252` is 63 hours of 15-minute data.
