"""Figure: every way one model was used to find LOR hours, next to the AEMO forecast (CPU only).

Each method raises as many alarms as the AEMO forecast, so more hits means higher precision and
higher recall. Reads outputs/learn_lor/, outputs/jev/ and results/; writes a PNG, a PDF and a CSV
to outputs/figures/.

Examples:
    uv run python scripts/make_method_comparison.py                        # Qwen2.5-7B, 2022
    uv run python scripts/make_method_comparison.py --model SmolLM2-360M
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hidden_states as hs  # noqa: E402
from learn_lor import OUT, PERIODS, load  # noqa: E402
from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark import supervised as sv  # noqa: E402
from lortrace.benchmark.preprocessing import load_manifest  # noqa: E402
from lortrace.benchmark.report import STYLE, plt  # noqa: E402  (sets the Agg backend)

NAMES = {"Qwen2.5-7B": "Qwen2.5 7B", "SmolLM2-360M": "SmolLM2 360M"}
C_LOR1, C_LOR2, INK, MUTED = "#9ecae1", "#08519c", "#1f2933", "#5f6b76"
COLUMNS = (90, 103, 120)  # where the numbers stand, right of the bars


def saved(path: Path, end_ts: np.ndarray) -> np.ndarray | None:
    if not path.is_file():
        print(f"left out, not found: {path.relative_to(ROOT)}")
        return None
    with np.load(path) as z:
        rows = pd.Index(z["end_ts"]).get_indexer(end_ts)
        if (rows < 0).any() or not np.isfinite(z["scores"][rows]).all():
            raise SystemExit(f"{path} does not cover these hours")
        return z["scores"][rows]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=list(NAMES), default="Qwen2.5-7B")
    parser.add_argument("--split", choices=list(PERIODS), default="val")
    args = parser.parse_args()

    data = load(args.split)
    end, severity, forecast = data["end_ts"], data["actual_sev"], data["forecast_sev"] > 0
    n, total = int(forecast.sum()), int((severity > 0).sum())
    names = load_manifest(hs.model_config("SmolLM2-360M"))["per_step_features"]
    learned, jev = OUT / "scores" / args.split, ROOT / "outputs" / "jev" / f"{args.model}-Instruct"
    groups = {
        f"{NAMES[args.model]}, no LOR labels": {
            "Original likelihood score": saved(ROOT / "results" / args.model / "val_test_scores.npz", end),
            **({"JEV (asked directly)*": saved(jev / f"{args.split}_scores.npz", end),
                "JEV without curtailment gap*":
                    saved(jev / f"{args.split}_without_curtailment_gap_scores.npz", end)}
               if args.model == "Qwen2.5-7B" else {}),
        },
        f"{NAMES[args.model]}, trained with LOR labels": {
            "Fine-tuned on LOR labels": saved(learned / f"{args.model} fine-tuned on labels.npz", end),
            "Hidden states": saved(learned / f"{args.model} hidden states.npz", end),
            "Hidden states + numbers": saved(learned / f"{args.model} hidden states + numbers.npz", end),
        },
        "No language model": {
            "Lowest surplus (rule)": bl.lowest_surplus(data, names),
            "Logistic regression (LOR labels)": saved(learned / "numbers logistic.npz", end),
        },
    }
    rows = [{"group": g, "method": m, **sv.hits_by_level(bl.flag_top(s, n), severity)}
            for g, methods in groups.items() for m, s in methods.items() if s is not None]
    rows.append({"group": "AEMO", "method": "AEMO forecast", **sv.hits_by_level(forecast, severity)})
    table = pd.DataFrame(rows)
    table["hits"] = table.lor1_hits + table.lor2_hits
    table["precision"], table["recall"] = table.hits / n, table.hits / total
    aemo = int(table.hits.iloc[-1])

    with plt.rc_context({**STYLE, "font.size": 8.5, "pdf.fonttype": 42}):
        fig, ax = plt.subplots(figsize=(7.2, 4.3), constrained_layout=True)
        y, ticks = 0.0, []
        for g, part in table.groupby("group", sort=False):
            if g != "AEMO":
                ax.text(0, y - 0.1, g, fontsize=8.5, fontweight="bold", color=INK, va="center")
                y += 0.75
            for r in part.itertuples():
                for left, width, color in ((0, r.lor1_hits, C_LOR1), (r.lor1_hits, r.lor2_hits, C_LOR2)):
                    ax.barh(y, width, left=left, height=0.62, color=color, edgecolor="white", linewidth=1)
                for x, text in zip(COLUMNS, (f"{r.hits}", f"{r.recall:.0%}", f"{r.precision:.0%}")):
                    ax.text(x, y, text, va="center", ha="right", fontsize=8.5, color=INK)
                ticks.append((y, r.method))
                y += 0.85
            y += 0.25
        for x, text in zip(COLUMNS, ("Hits", "Recall", "Precision")):
            ax.text(x, -0.1, text, va="center", ha="right", fontsize=8, color=MUTED)
        ax.axvline(aemo, color=MUTED, lw=1, ls="--", zorder=2.5)
        ax.set_yticks([t for t, _ in ticks], [m for _, m in ticks])
        ax.set_ylim(y - 0.4, -0.5)
        ax.set_xlim(0, COLUMNS[-1] + 1)
        ax.set_xticks(range(0, 81, 20))
        ax.spines["bottom"].set_bounds(0, 80)
        note = "\n* The instruct version of the model, not fine-tuned." if any("*" in m for m in table.method) else ""
        ax.set_xlabel(f"LOR hours found in {PERIODS[args.split]}, out of {total}. Each method raises {n} alarms. "
                      f"Dashed line: AEMO.{note}", fontsize=8, loc="left")
        ax.grid(False)
        ax.tick_params(axis="y", length=0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (C_LOR1, C_LOR2)]
        fig.legend(handles, ["LOR1 hours", "LOR2 hours"], loc="outside upper right", ncols=2, frameon=False,
                   fontsize=8, title=None)
        out = ROOT / "outputs" / "figures"
        out.mkdir(parents=True, exist_ok=True)
        stem = out / f"method_comparison_{args.model}_{args.split}"
        for suffix in (".png", ".pdf"):
            fig.savefig(f"{stem}{suffix}", dpi=300)
    table.to_csv(f"{stem}.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(table.to_string(index=False, float_format="%.3f"))
    print(f"wrote {stem}.png, .pdf and .csv")


if __name__ == "__main__":
    main()
