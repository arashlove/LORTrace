"""Compare the backbones with two simple baselines and the AEMO forecast (CPU, minutes).

  Lowest surplus    ranks windows by their lowest availability minus demand.
  Isolation Forest  scikit-learn defaults, fitted on the same 20,000 training windows and
                    the same rounded values as the LLMs. Averaged over 10 seeds.

Precision, recall and F1 flag as many windows as the AEMO forecast does, so every row
raises the same number of alarms. Needs data/ (scripts/download_assets.py --only data)
and the released scores in results/.

Example:
    uv run python scripts/baselines.py
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark.config import load_config, processed_dir  # noqa: E402
from lortrace.benchmark.preprocessing import EVAL_SPLIT, load_manifest, load_split  # noqa: E402
from lortrace.benchmark.report import load_models  # noqa: E402
from lortrace.benchmark.training import _select_training_windows  # noqa: E402

PERIODS = {"all": ("2022-01-01", "2025-01-01"), "2022": ("2022-01-01", "2023-01-01"),
           "2023-24": ("2023-01-01", "2025-01-01")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default="configs/models/SmolLM2-360M.yaml",
                        help="Any backbone config: they all share the data settings.")
    parser.add_argument("--seeds", type=int, default=10, help="Isolation Forest runs to average (default: 10).")
    parser.add_argument("--out", default="results/baselines.csv")
    args = parser.parse_args()

    cfg = load_config(ROOT / args.config)
    if not (processed_dir(cfg) / "test.npz").is_file():
        subprocess.check_call([sys.executable, str(ROOT / "scripts" / "preprocess.py"), "--config", args.config], cwd=ROOT)
    names = load_manifest(cfg)["per_step_features"]
    train, ev = load_split(cfg, "train"), load_split(cfg, EVAL_SPLIT)
    actual, forecast = ev["actual_sev"] > 0, ev["forecast_sev"] > 0

    fit = bl.window_table(train)[_select_training_windows(cfg, train)]
    table = bl.window_table(ev)
    scores = {"Lowest surplus": [bl.lowest_surplus(ev, names)],
              "Isolation Forest": [bl.isolation_forest(fit, table, cfg.seed + i) for i in range(args.seeds)]}
    for m in load_models(ROOT / "results"):
        with np.load(m["scores_path"]) as z:
            if not np.array_equal(z["end_ts"], ev["end_ts"]):
                raise SystemExit(f"{m['folder']}: scores and windows do not line up")
            scores[m["label"]] = [z["scores"]]

    rows = []
    for period, (start, end) in PERIODS.items():
        ts = ev["end_ts"].astype("datetime64[ns]")
        keep = (ts > np.datetime64(start)) & (ts <= np.datetime64(end))
        y, f = actual[keep], forecast[keep]
        rows.append({"period": period, "method": "AEMO forecast", **bl.alarm_metrics(f, y)})
        for name, runs in scores.items():
            runs = pd.DataFrame([bl.score_metrics(s[keep], y, int(f.sum())) for s in runs])
            rows.append({"period": period, "method": name, **runs.mean(),
                         "roc_auc_min": runs.roc_auc.min(), "roc_auc_max": runs.roc_auc.max()})
    cols = ["period", "method", "roc_auc", "roc_auc_min", "roc_auc_max", "average_precision",
            "alarms", "hits", "precision", "recall", "f1"]
    out = pd.DataFrame(rows)[cols]
    out.to_csv(ROOT / args.out, index=False, float_format="%.4f", lineterminator="\n")
    print(out[out.period == "all"].drop(columns="period").to_string(index=False, float_format="%.3f"))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
