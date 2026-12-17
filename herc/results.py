"""One folder per run: config snapshot, tables, figures and a machine-readable summary.

    results/
    ├── runs.csv                      # one line per run (id, command, best combination, coins, ...)
    └── 20261217_120000_run/
        ├── config.json
        ├── summary.json
        ├── *.csv
        └── figures/*.png
"""

import json
from datetime import datetime

import pandas as pd


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):                      # numpy scalars
        return value.item()
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    return value


class RunStore:
    def __init__(self, cfg, command):
        self.root = cfg.path(cfg.results_dir)
        self.run_id = f"{datetime.now():%Y%m%d_%H%M%S}_{command}"
        self.dir = self.root / self.run_id
        self.dir.mkdir(parents=True, exist_ok=False)
        self.command = command
        self.summary = {"run_id": self.run_id, "command": command,
                        "started": datetime.now().isoformat(timespec="seconds")}
        self.write_json("config.json", cfg.to_dict())

    def path(self, name):
        path = self.dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def write_csv(self, name, df, index=True):
        df.to_csv(self.path(name), index=index)
        return self.path(name)

    def write_json(self, name, data):
        self.path(name).write_text(json.dumps(_jsonable(data), indent=2), encoding="utf-8")

    def save_figure(self, name, fig):
        import matplotlib.pyplot as plt

        fig.savefig(self.path(f"figures/{name}"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    def record(self, **items):
        self.summary.update(items)

    def finish(self):
        self.summary["finished"] = datetime.now().isoformat(timespec="seconds")
        self.write_json("summary.json", self.summary)
        index_row = {
            "run_id": self.run_id,
            "command": self.command,
            "folds": self.summary.get("folds"),
            "best_combination": self.summary.get("best_combination"),
            "best_test_sharpe": self.summary.get("best_test_sharpe"),
            "selected_coins": " ".join(self.summary.get("selected_coins", [])),
            "price_similar_coins": " ".join(self.summary.get("price_similar_coins", [])),
        }
        index = self.root / "runs.csv"
        pd.DataFrame([index_row]).to_csv(index, mode="a", header=not index.exists(), index=False)
        return self.dir
