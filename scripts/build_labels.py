"""Build the LOR labels in data/labels/ from the AEMO market notices in data/raw/ (CPU, minutes).

The labels are already in the repository, so this is only needed to check them or to
change how they are built.

Examples:
    uv run python scripts/build_labels.py --check    # rebuild and compare with data/labels/
    uv run python scripts/build_labels.py            # rebuild and overwrite data/labels/
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lortrace.labels import BASELINE_MINUTES, build_labels  # noqa: E402

RAW = ROOT / "data" / "raw"
LABELS = ROOT / "data" / "labels"


def write(table: pd.DataFrame, path: Path) -> None:
    compression = {"method": "xz", "preset": 1} if path.suffix == ".xz" else None
    table.to_csv(path, index=False, lineterminator="\n", compression=compression)


def same(a: Path, b: Path) -> bool:
    """Compare contents, so the result does not depend on the compressor version."""
    return a.is_file() and b.is_file() and pd.read_csv(a, dtype=str).equals(pd.read_csv(b, dtype=str))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", action="store_true", help="Compare with data/labels/ instead of overwriting it.")
    parser.add_argument("--horizon", type=int, default=BASELINE_MINUTES,
                        help="Forecast labels: minutes a forecast must be published ahead (default: %(default)s).")
    args = parser.parse_args()

    if not (RAW / "market_notices").is_dir():
        parser.error("data/raw/market_notices is missing: run scripts/download_assets.py --only data first")

    tables = build_labels(RAW / "market_notices", RAW / "market_notices_2024.csv.gz", args.horizon)
    print(f"{len(tables['actual_intervals.csv'])} actual intervals, {len(tables['forecast_periods.csv'])} forecast "
          f"periods, {len(tables['needs_review.csv'])} notices listed for review")

    if not args.check:
        LABELS.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            write(table, LABELS / name)
            print(f"  wrote {(LABELS / name).relative_to(ROOT)}")
        return

    different = []
    with tempfile.TemporaryDirectory() as tmp:
        for name, table in tables.items():
            write(table, Path(tmp) / name)
            ok = same(Path(tmp) / name, LABELS / name)
            print(f"  {name}: {'identical' if ok else 'DIFFERENT'}")
            if not ok:
                different.append(name)
    sys.exit(1 if different else 0)


if __name__ == "__main__":
    main()
