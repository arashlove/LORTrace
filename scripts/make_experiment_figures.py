"""Figures for the main follow-up experiment: the score without the curtailment gap (CPU only).

  fig6_precision_recall     SmolLM2 360M against the simple baselines and the AEMO forecast.
  fig7_feature_shares       What the score is made of, in all windows and in false alarms.
  fig8_gap_not_counted      ROC-AUC before and after, three backbones.

fig7 and fig8 read results/experiments/. fig6 also needs data/ and the per-feature scores in
outputs/experiments/features/ (docs/experiments.md).

Example:
    uv run python scripts/make_experiment_figures.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from lortrace.benchmark.report import BACKBONES, C_FORECAST, C_TEXT, STYLE, plt  # noqa: E402  (sets the Agg backend)
from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark.config import load_config  # noqa: E402
from lortrace.benchmark.preprocessing import EVAL_SPLIT, load_manifest, load_split  # noqa: E402
from lortrace.benchmark.training import _select_training_windows  # noqa: E402
from experiments import GAP, MODELS, OUT, current_labels  # noqa: E402

PERIODS = {"val": "2022", "test": "2023 to July 2024"}
C_NEW, C_OLD, C_SURPLUS, C_FOREST = "#2171b5", "#8a949f", "#e0791b", "#1f9e77"
PAPER = {**STYLE, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7.5,
         "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42}
FEATURES = {"RRP": "Price", "TOTALDEMAND": "Demand", "TEMPERATURE": "Temperature",
            "AVAILABLEGENERATION": "Available generation", "NETINTERCHANGE": "Net interchange",
            "TOTALINTERMITTENTGENERATION": "Wind and solar", "reserve_margin": "Surplus",
            GAP: "Curtailment gap", "calendar and battery": "Calendar and battery"}


def fig_precision_recall(model: str):
    """Precision against recall at every number of alarms; AEMO gives one fixed set of alarms."""
    from sklearn.metrics import precision_recall_curve

    cfg = load_config(ROOT / "configs" / "models" / f"{model}.yaml")
    names = load_manifest(cfg)["per_step_features"]
    train, ev = load_split(cfg, "train"), load_split(cfg, EVAL_SPLIT)
    surplus = bl.lowest_surplus(ev, names)
    forest = bl.isolation_forest(bl.window_table(train)[_select_training_windows(cfg, train)],
                                 bl.window_table(ev), cfg.seed)
    folder = ROOT / OUT / "features" / model
    gap = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))["features"]["per_step"].index(GAP)
    with plt.rc_context(PAPER):
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.75), sharey=True)
        for ax, (split, title) in zip(axes, PERIODS.items()):
            with np.load(folder / "scores" / f"{split}_scores.npz") as z:
                end_ts, total, part = z["end_ts"], z["scores"], z["feature_scores"][:, gap]
            actual, forecast = current_labels(model, end_ts)
            rows = pd.Index(ev["end_ts"]).get_indexer(end_ts)
            assert (rows >= 0).all()
            label = BACKBONES[model][0]
            for name, score, color, style, width in (
                ("Lowest surplus", surplus[rows], C_SURPLUS, "-", 1.5),
                ("Isolation Forest", forest[rows], C_FOREST, ":", 1.6),
                (label, total, C_OLD, "--", 1.5),
                (f"{label}, gap not counted", total - part, C_NEW, "-", 2.0),
            ):
                precision, recall, _ = precision_recall_curve(actual, score)
                ax.plot(recall, precision, color=color, ls=style, lw=width, label=name, drawstyle="steps-post")
            m = bl.alarm_metrics(forecast, actual)
            ax.plot(m["recall"], m["precision"], "*", ms=12, color=C_FORECAST, mec="white", mew=0.8, ls="",
                    label="AEMO forecast", zorder=6)
            ax.axhline(actual.mean(), color="#aaaaaa", lw=0.8, zorder=1, label="Random")
            ax.set(title=f"{title} ({int(actual.sum())} LOR hours)", xlabel="Recall", xlim=(0, 1), ylim=(0, 1.0))
        axes[0].set_ylabel("Precision")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0.13, 1, 1))
        fig.legend(handles, labels, loc="lower center", ncol=3, columnspacing=1.6, handlelength=2.4)
    return fig


def fig_feature_shares(model: str, tables: Path):
    """Share of the score per feature: all windows against false alarms."""
    with plt.rc_context(PAPER):
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.6), sharey=True, sharex=True)
        order = None
        for ax, (split, title) in zip(axes, PERIODS.items()):
            t = pd.read_csv(tables / f"features_{split}.csv").query("model == @model").set_index("feature")
            if order is None:
                order = t.share_false_alarms.sort_values().index
            t = t.loc[order]
            y = np.arange(len(t))
            for yi, (name, r) in enumerate(t.iterrows()):
                color, strong = (C_NEW, True) if name == GAP else (C_OLD, False)
                a, b = 100 * r.share_all, 100 * r.share_false_alarms
                ax.plot([a, b], [yi, yi], color=color, lw=2 if strong else 1.3, zorder=2)
                ax.plot(a, yi, "o", ms=5.5, mfc="white", mec=color, mew=1.4, zorder=3)
                ax.plot(b, yi, "o", ms=6, mfc=color, mec="white", mew=0.6, zorder=4)
                if strong:
                    ax.text(a - 0.9, yi, f"{a:.0f}%", ha="right", va="center", color=C_TEXT, fontsize=7.5)
                    ax.text(b + 0.9, yi, f"{b:.0f}%", ha="left", va="center", color=C_TEXT, fontsize=7.5)
            ax.set(title=title, xlabel="Share of the anomaly score (%)", xlim=(0, 30))
            ax.set_yticks(y, [FEATURES[n] for n in t.index])
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
        key = [plt.Line2D([], [], marker="o", ls="", ms=5.5, mfc="white", mec=C_TEXT, mew=1.4, label="All hours"),
               plt.Line2D([], [], marker="o", ls="", ms=6, color=C_TEXT, label="False alarms")]
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.legend(handles=key, loc="lower center", ncol=2)
    return fig


def fig_gap_not_counted(tables: Path):
    """ROC-AUC of the released adapters before and after leaving the gap out of the score."""
    with plt.rc_context(PAPER):
        fig, axes = plt.subplots(1, 2, figsize=(7, 1.75), sharey=True, sharex=True)
        for ax, (split, title) in zip(axes, PERIODS.items()):
            t = pd.read_csv(tables / f"summary_{split}.csv").pivot(index="model", columns="run", values="roc_auc")
            for yi, model in enumerate(reversed(MODELS)):
                a = t.loc[model, "released adapter"]
                b = t.loc[model, "released adapter, gap not counted"]
                ax.annotate("", (b - 0.004, yi), (a + 0.004, yi), arrowprops={"arrowstyle": "-", "color": "#b8c0c8", "lw": 1.6})
                ax.plot(a, yi, "o", ms=6.5, color=C_OLD, mec="white", mew=0.6, zorder=3)
                ax.plot(b, yi, "o", ms=7, color=C_NEW, mec="white", mew=0.6, zorder=3)
                ax.text(a - 0.009, yi, f"{a:.3f}", ha="right", va="center", color=C_TEXT, fontsize=7.5)
                ax.text(b + 0.009, yi, f"{b:.3f}", ha="left", va="center", color=C_TEXT, fontsize=7.5)
            ax.set(title=title, xlabel="ROC-AUC (0.5 = random)", xlim=(0.5, 0.9), ylim=(-0.5, len(MODELS) - 0.5))
            ax.set_yticks(range(len(MODELS)), [BACKBONES[m][0] for m in reversed(MODELS)])
            ax.grid(axis="y", visible=False)
            ax.tick_params(axis="y", length=0)
        key = [plt.Line2D([], [], marker="o", ls="", ms=6.5, color=C_OLD, label="Full score"),
               plt.Line2D([], [], marker="o", ls="", ms=7, color=C_NEW, label="Curtailment gap not counted")]
        fig.tight_layout(rect=(0, 0.1, 1, 1))
        fig.legend(handles=key, loc="lower center", ncol=2)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=MODELS, default=MODELS[0], help="Backbone in fig6 and fig7.")
    parser.add_argument("--tables", default="results/experiments", help="Folder with the experiment tables.")
    parser.add_argument("--out", default="outputs/figures", help="Output folder (default: outputs/figures).")
    args = parser.parse_args()
    tables, out = ROOT / args.tables, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in (("fig6_precision_recall", fig_precision_recall(args.model)),
                      ("fig7_feature_shares", fig_feature_shares(args.model, tables)),
                      ("fig8_gap_not_counted", fig_gap_not_counted(tables))):
        for ext in ("png", "pdf"):
            fig.savefig(out / f"{name}.{ext}")
        plt.close(fig)
        print(f"wrote {name}")


if __name__ == "__main__":
    main()
