"""Compare two sets of backbone results, e.g. released scores vs a rescore (CPU only).

For every backbone present in both folders, prints the headline metrics side by
side (old -> new, and the change), how closely the two score vectors agree, and
a sign-confound check: the Spearman correlation between each window's score and
the number of negative values serialized in it. A score that tracks the minus
count is measuring tokenization of the sign, not market stress.

The sign check needs the preprocessed splits (outputs/processed/, written by
scripts/preprocess.py or any rescore run); it is skipped if they are missing.

Examples:
    uv run python scripts/compare_results.py
    uv run python scripts/compare_results.py --old results --new outputs/rescore --csv outputs/compare.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lortrace.benchmark.config import load_config  # noqa: E402
from lortrace.benchmark.preprocessing import EVAL_SPLIT, load_split  # noqa: E402
from lortrace.benchmark.report import at_q, avg_precision, load_models, roc_auc  # noqa: E402

METRICS = [
    ("ROC-AUC", roc_auc),
    ("AP", avg_precision),
    ("Recall q90", lambda m: at_q(m, "q90", "recall")),
    ("Recall q95", lambda m: at_q(m, "q95", "recall")),
    ("Recall q99", lambda m: at_q(m, "q99", "recall")),
]


def _scores(model: dict) -> pd.Series | None:
    path = model.get("scores_path")
    if path is None:
        return None
    with np.load(path, allow_pickle=False) as z:
        return pd.Series(z["scores"], index=pd.to_datetime(z["end_ts"]))


def _negative_counts(processed: Path) -> pd.Series | None:
    cfg = load_config(ROOT / "configs" / "base.yaml")
    cfg.artifacts.processed_dir = str(processed)
    try:
        data = load_split(cfg, EVAL_SPLIT)
    except FileNotFoundError:
        return None
    # format_scaled_value writes "%.1f", so every value < 0 (even -0.04 -> "-0.0")
    # is serialized with a leading minus sign. NaN -> "Unknown" (no sign).
    X = data["X"]
    neg = (np.nan_to_num(X, nan=0.0) < 0).reshape(len(X), -1).sum(axis=1)
    return pd.Series(neg, index=pd.to_datetime(data["end_ts"]))


def _rho(a: pd.Series, b: pd.Series) -> float:
    joined = pd.concat([a, b], axis=1, join="inner").dropna()
    if len(joined) < 3:
        return float("nan")
    return float(spearmanr(joined.iloc[:, 0], joined.iloc[:, 1]).statistic)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--old", default="results", help="Reference results folder (default: results).")
    parser.add_argument("--new", default="outputs/rescore", help="New results folder (default: outputs/rescore).")
    parser.add_argument("--processed", default="outputs/processed", help="Preprocessed splits for the sign check.")
    parser.add_argument("--csv", help="Also write the comparison table to this CSV path.")
    args = parser.parse_args()

    old = {m["folder"]: m for m in load_models(ROOT / args.old)}
    new = {m["folder"]: m for m in load_models(ROOT / args.new)}
    common = [f for f in new if f in old]  # display order from load_models
    if not common:
        sys.exit(f"No backbone has metrics in both {args.old}/ and {args.new}/.")
    missing = sorted(set(old) - set(new))

    neg = _negative_counts(ROOT / args.processed)
    if neg is None:
        print(f"(sign check skipped: no preprocessed splits in {args.processed}/)")

    rows = []
    for f in common:
        o, n = old[f], new[f]
        row: dict[str, object] = {"Backbone": n["label"]}
        for name, fn in METRICS:
            row[f"{name} old"], row[f"{name} new"] = fn(o), fn(n)
            row[f"{name} delta"] = fn(n) - fn(o)
        s_old, s_new = _scores(o), _scores(n)
        row["Score rho old~new"] = _rho(s_old, s_new) if s_old is not None and s_new is not None else float("nan")
        if neg is not None:
            row["Sign rho old"] = _rho(s_old, neg) if s_old is not None else float("nan")
            row["Sign rho new"] = _rho(s_new, neg) if s_new is not None else float("nan")
        rows.append(row)
    table = pd.DataFrame(rows)

    show = ["Backbone"]
    for name, _ in METRICS[:3]:
        show += [f"{name} old", f"{name} new", f"{name} delta"]
    show += [c for c in ("Score rho old~new", "Sign rho old", "Sign rho new") if c in table]
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table[show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\n{len(common)} backbone(s) compared: {args.old}/ (old) vs {args.new}/ (new).")
    if missing:
        print(f"Not in {args.new}/ yet: {', '.join(missing)}")
    print("Sign rho = Spearman correlation between window score and number of negative values.")

    if args.csv:
        out = ROOT / args.csv
        out.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(out, index=False, float_format="%.6f")
        print(f"Wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
