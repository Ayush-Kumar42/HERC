"""Settings for a HERC run. Every field can be set from a JSON file or the command line."""

import json
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # repository root


@dataclass
class HercConfig:
    # --- data ---------------------------------------------------------------
    prices_file: str = "data/merged_crypto_data.csv"
    time_column: str = "Open Time"
    asset_column: str = "cryptocoin"
    price_column: str = "Close"
    # Drop coins with prices on fewer than this share of timestamps before aligning.
    # 0.0 reproduces the original study: every coin is kept, so only timestamps where
    # all coins trade survive (about 10 days, because some pairs listed late).
    min_coverage: float = 0.0

    # --- walk-forward cross-validation ----------------------------------------
    train_size: int = 252
    test_size: int = 60
    max_folds: int = 0                      # 0 = all folds (use a small number for quick checks)

    # --- hyper-parameter search space -------------------------------------------
    distances: list = field(default_factory=lambda: ["Pearson", "Spearman", "Kendall"])
    risk_measures: list = field(default_factory=lambda: ["CVaR", "CDaR", "Std Dev"])
    linkages: list = field(default_factory=lambda: ["Single", "Complete", "Average", "Ward"])
    include_equal_weighted: bool = True
    objective: str = "test_sharpe"          # column of the fold scores to maximise
    n_jobs: int = -1                        # parallel workers for the search (-1 = all cores)

    # --- cluster selection ----------------------------------------------------
    selection_distance: str = "Pearson"
    selection_linkage: str = "Ward"
    selection_use_best: bool = False        # True: cluster with the optimised distance/linkage
    min_cluster_size: int = 3               # "more than two coins"
    price_band: float = 10.0                # keep coins within band x of the cluster median price

    # --- asset ranking -----------------------------------------------------------
    consistency_threshold: float = 0.75     # share of folds with a non-zero weight

    # --- gap statistic -------------------------------------------------------------
    gap_max_k: int = 12
    gap_refs: int = 20
    seed: int = 42

    # --- outputs --------------------------------------------------------------------
    results_dir: str = "results"
    export_dir: str = "exports"
    make_plots: bool = True

    @classmethod
    def from_json(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        unknown = set(data) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"Unknown config keys in {path}: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self):
        return asdict(self)

    def path(self, value):
        """Resolve a configured path; relative paths are relative to the repository root."""
        path = Path(value).expanduser()
        return path if path.is_absolute() else ROOT / path


def display_path(path):
    """``path`` relative to the repository root when it lies inside it (for stored results)."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)
