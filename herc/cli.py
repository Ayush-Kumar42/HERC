"""Command line for the HERC pipeline.

    python -m herc run                  # optimize -> select -> rank -> gap
    python -m herc optimize             # hyper-parameter search only
    python -m herc select [--export]    # cluster selection (+ write datasets to exports/)
    python -m herc rank --combination Spearman+CDaR+Ward
    python -m herc gap
    python -m herc report               # rebuild results/README.md from the stored runs

Common options: --config my.json, --min-coverage 0.9, --train-size 252, --test-size 60,
--max-folds 5, --n-jobs 4, --no-plots. Results go to results/<run id>/.
"""

import argparse
import sys
import time

from .config import HercConfig, display_path
from .data import load_market_data
from .pipeline import log, stage_gap, stage_optimize, stage_rank, stage_select
from .results import RunStore

COMMANDS = ("run", "optimize", "select", "rank", "gap", "report")
OVERRIDES = {  # CLI flag -> (config field, type)
    "--prices-file": ("prices_file", str),
    "--min-coverage": ("min_coverage", float),
    "--train-size": ("train_size", int),
    "--test-size": ("test_size", int),
    "--max-folds": ("max_folds", int),
    "--n-jobs": ("n_jobs", int),
    "--objective": ("objective", str),
    "--price-band": ("price_band", float),
    "--results-dir": ("results_dir", str),
}


def parse_args(argv):
    parser = argparse.ArgumentParser(prog="python -m herc", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--config", help="JSON file with HercConfig fields")
    for flag, (_, typ) in OVERRIDES.items():
        parser.add_argument(flag, type=typ)
    parser.add_argument("--combination", help="for `rank`: e.g. Spearman+CDaR+Ward (default: search winner)")
    parser.add_argument("--export", action="store_true",
                        help="write best_cluster_data.csv / best_cluster_similar_price.zip to exports/")
    parser.add_argument("--no-plots", action="store_true")
    return parser.parse_args(argv)


def build_config(args):
    cfg = HercConfig.from_json(args.config) if args.config else HercConfig()
    for flag, (name, _) in OVERRIDES.items():
        value = getattr(args, flag.lstrip("-").replace("-", "_"))
        if value is not None:
            setattr(cfg, name, value)
    if args.no_plots:
        cfg.make_plots = False
    return cfg


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    if args.command == "report":
        from .report import write_report

        cfg = build_config(args)
        log(f"Wrote {display_path(write_report(cfg.path(cfg.results_dir)))}")
        return
    if args.command == "rank" and not args.combination:
        raise SystemExit("`rank` needs --combination (or use `run`, which takes the search winner)")
    try:
        cfg = build_config(args)
    except (ValueError, OSError) as exc:
        raise SystemExit(f"Config error: {exc}")
    started = time.time()

    data = load_market_data(cfg)
    store = RunStore(cfg, args.command)
    store.record(config_file=display_path(args.config) if args.config else "defaults",
                 n_assets=data.returns.shape[1], dropped_low_coverage=data.dropped,
                 n_observations=len(data.returns),
                 sample_start=data.returns.index.min(), sample_end=data.returns.index.max())
    log(f"Run {store.run_id}: {data.returns.shape[1]} coins, {len(data.returns):,} aligned returns "
        f"({data.returns.index.min()} -> {data.returns.index.max()})"
        + (f"; dropped {len(data.dropped)} low-coverage coins" if data.dropped else ""))

    best = None
    if args.command in ("run", "optimize"):
        best = stage_optimize(cfg, data, store)
    if args.command in ("run", "select"):
        stage_select(cfg, data, store, best=best, export=args.export)
    if args.command in ("run", "rank"):
        stage_rank(cfg, data, store, args.combination or best)
    if args.command in ("run", "gap"):
        stage_gap(cfg, data, store)

    store.record(elapsed_seconds=round(time.time() - started, 1))
    log(f"Results: {display_path(store.finish())}")


if __name__ == "__main__":
    main()
