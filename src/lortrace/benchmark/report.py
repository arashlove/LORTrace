"""Summary tables and figures across backbones (CPU only).

Everything is computed from the per-model evaluation outputs in a results folder
(``results/<model>/metrics_actual_lor.json`` and ``val_test_scores.npz``) and,
when present, ``weights/<model>/training_metrics.json``. No GPU or model weights
are needed.

Used by ``scripts/make_figures.py`` (PNG/PDF + CSV) and ``report/results.qmd``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open windows

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

QUANTILES = ("q90", "q95", "q99")
Q_FLOAT = {"q90": 0.90, "q95": 0.95, "q99": 0.99}
SEVERITIES = ("LOR1", "LOR2", "LOR3")

# Display order (grouped by family, smallest -> largest within a family), label and nominal size.
BACKBONES: dict[str, tuple[str, str]] = {
    "SmolLM2-135M": ("SmolLM2 135M", "135M"),
    "SmolLM2-360M": ("SmolLM2 360M", "360M"),
    "SmolLM-1.7B": ("SmolLM 1.7B", "1.7B"),
    "SmolLM2-1.7B": ("SmolLM2 1.7B", "1.7B"),
    "gemma-3-270m": ("Gemma 3 270M", "270M"),
    "gemma-3-1b-base": ("Gemma 3 1B (base)", "1B"),
    "gemma-2-2b": ("Gemma 2 2B IT", "2B"),
    "gemma-2-2b-base": ("Gemma 2 2B (base)", "2B"),
    "Qwen2.5-0.5B": ("Qwen2.5 0.5B", "0.5B"),
    "Qwen2.5-1.5B": ("Qwen2.5 1.5B", "1.5B"),
    "Qwen2.5-7B": ("Qwen2.5 7B", "7B"),
    "Qwen2.5-VL-7B-Instruct": ("Qwen2.5-VL 7B Instruct", "7B"),
    "mistral-7b-v0.3": ("Mistral 7B v0.3", "7B"),
    "Cosmos-Reason1-7B": ("Cosmos Reason1 7B", "7B"),
    "Llama-3.1-8B": ("Llama 3.1 8B", "8B"),
}

# Family of each backbone, and one colour ramp per family (light -> dark, in display order).
FAMILY: dict[str, str] = {
    "SmolLM2-135M": "SmolLM", "SmolLM2-360M": "SmolLM", "SmolLM-1.7B": "SmolLM", "SmolLM2-1.7B": "SmolLM",
    "gemma-3-270m": "Gemma", "gemma-3-1b-base": "Gemma", "gemma-2-2b": "Gemma", "gemma-2-2b-base": "Gemma",
    "Qwen2.5-0.5B": "Qwen", "Qwen2.5-1.5B": "Qwen", "Qwen2.5-7B": "Qwen", "Qwen2.5-VL-7B-Instruct": "Qwen",
    "mistral-7b-v0.3": "Mistral", "Cosmos-Reason1-7B": "Cosmos", "Llama-3.1-8B": "Llama",
}
FAMILY_RAMPS: dict[str, list[str]] = {
    "SmolLM": ["#7fb8da", "#4a98c9", "#2171b5", "#084a91"],
    "Gemma": ["#86cc85", "#4aaf61", "#228a45", "#00682a"],
    "Qwen": ["#fd9a4b", "#f3701b", "#d84801", "#9c3303"],
    "Mistral": ["#6a3d9a"],
    "Cosmos": ["#c2185b"],
    "Llama": ["#4d4d4d"],
}

# Colours: black for the Forecast LOR reference, grey/orange for non-LOR vs Actual LOR distributions.
C_FORECAST = "#111111"
C_NONLOR = "#9aa5b1"
C_LOR = "#eb6834"
C_TEXT = "#333333"

STYLE = {
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#888888",
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linewidth": 0.6,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "xtick.color": C_TEXT,
    "ytick.color": C_TEXT,
}


# ----------------------------------------------------------------------------- loading


def _load_json(path: Path) -> dict[str, Any] | None:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _first(folder: Path, names: list[str]) -> Path | None:
    return next((folder / n for n in names if (folder / n).is_file()), None)


def load_models(results_dir: Path, weights_dir: Path | None = None) -> list[dict[str, Any]]:
    """One entry per backbone folder holding ``metrics_actual_lor.json``, in display order."""
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise FileNotFoundError(f"results folder not found: {results_dir}")
    models = []
    for child in sorted(p for p in results_dir.iterdir() if p.is_dir()):
        mpath = _first(child, ["metrics_actual_lor.json", "evaluation/metrics_actual_lor.json"])
        metrics = _load_json(mpath) if mpath else None
        if metrics is None:
            continue
        tpath = None
        if weights_dir is not None:
            tpath = _first(Path(weights_dir) / child.name, ["training_metrics.json"])
        tpath = tpath or _first(child, ["training_metrics.json", "model/training_metrics.json"])
        label, size = BACKBONES.get(child.name, (child.name, "?"))
        models.append(
            {
                "folder": child.name,
                "label": label,
                "size": size,
                "metrics": metrics,
                "train": (_load_json(tpath) if tpath else None) or {},
                "scores_path": _first(child, ["val_test_scores.npz", "scores/val_test_scores.npz"]),
            }
        )
    if not models:
        raise FileNotFoundError(f"no metrics_actual_lor.json under {results_dir}")
    order = {k: i for i, k in enumerate(BACKBONES)}
    models.sort(key=lambda m: (order.get(m["folder"], len(order)), m["folder"]))
    return models


# ----------------------------------------------------------------------------- metric access


def _bd(m: dict[str, Any], q: str) -> dict[str, Any]:
    return ((m["metrics"].get("by_quantile") or {}).get(q) or {}).get("binary_detection") or {}


def _num(v: Any) -> float:
    return float(v) if v is not None else float("nan")


def roc_auc(m: dict[str, Any]) -> float:
    return _num((m["metrics"].get("ranking_metrics") or {}).get("roc_auc"))


def avg_precision(m: dict[str, Any]) -> float:
    return _num((m["metrics"].get("ranking_metrics") or {}).get("average_precision"))


def at_q(m: dict[str, Any], q: str, key: str) -> float:
    return _num(_bd(m, q).get(key))


def sev_recall(m: dict[str, Any], q: str, sev: str) -> float:
    by_q = (m["metrics"].get("by_quantile") or {}).get(q) or {}
    return _num(((by_q.get("per_severity_recall") or {}).get(sev) or {}).get("recall"))


def forecast_baseline(models: list[dict[str, Any]]) -> dict[str, Any]:
    for m in models:
        bench = m["metrics"].get("lor_benchmark") or m["metrics"].get("forecast_lor_benchmark")
        if bench:
            return bench
    return {}


def forecast_recall(models: list[dict[str, Any]]) -> float:
    return _num(forecast_baseline(models).get("recall"))


def forecast_sev_recall(models: list[dict[str, Any]], sev: str) -> float:
    per = forecast_baseline(models).get("per_severity_recall") or {}
    return _num((per.get(sev) or {}).get("recall"))


def cohort(models: list[dict[str, Any]]) -> dict[str, Any]:
    m0 = models[0]
    n_eval = int(m0["metrics"].get("n_eval_labeled") or 0)
    n_pos = int(_bd(m0, "q95").get("n_positive") or 0)
    return {"n_models": len(models), "n_eval": n_eval, "n_pos": n_pos,
            "prevalence": n_pos / max(n_eval, 1), "forecast_recall": forecast_recall(models)}


def has_severity(models: list[dict[str, Any]], sev: str) -> bool:
    """True if any evaluation window has this Actual LOR severity."""
    m0 = models[0]
    by_q = (m0["metrics"].get("by_quantile") or {}).get("q90") or {}
    return int(((by_q.get("per_severity_recall") or {}).get(sev) or {}).get("n") or 0) > 0


# ----------------------------------------------------------------------------- tables


def table_ranking(models: list[dict[str, Any]]) -> pd.DataFrame:
    """ROC-AUC, AP, recall at q90/q95/q99 and the q90 gap to Forecast LOR."""
    base = forecast_recall(models)
    rows = [
        {
            "Backbone": m["label"],
            "Size": m["size"],
            "ROC-AUC": roc_auc(m),
            "AP": avg_precision(m),
            **{f"Recall {q}": at_q(m, q, "recall") for q in QUANTILES},
            "Delta Forecast q90": at_q(m, "q90", "recall") - base,
        }
        for m in models
    ]
    rows.append({"Backbone": "Forecast LOR baseline", "Recall q90": base, "Delta Forecast q90": 0.0})
    return pd.DataFrame(rows)


def table_precision_f1(models: list[dict[str, Any]]) -> pd.DataFrame:
    """Precision, F1 and false-positive rate at each quantile."""
    rows = []
    for m in models:
        row: dict[str, Any] = {"Backbone": m["label"]}
        for q in QUANTILES:
            row[f"Precision {q}"] = at_q(m, q, "precision")
            row[f"F1 {q}"] = at_q(m, q, "f1")
            row[f"FPR {q}"] = at_q(m, q, "false_positive_rate")
        rows.append(row)
    return pd.DataFrame(rows)


def table_severity(models: list[dict[str, Any]]) -> pd.DataFrame:
    """Per-severity Actual LOR recall at q90 and q95 (NaN = no windows of that severity)."""
    rows = []
    for m in models:
        row: dict[str, Any] = {"Backbone": m["label"]}
        for q in ("q90", "q95"):
            for sev in SEVERITIES:
                row[f"{sev} {q}"] = sev_recall(m, q, sev) if has_severity(models, sev) else np.nan
        rows.append(row)
    row = {"Backbone": "Forecast LOR baseline"}
    for sev in SEVERITIES:
        row[f"{sev} q90"] = forecast_sev_recall(models, sev) if has_severity(models, sev) else np.nan
    rows.append(row)
    return pd.DataFrame(rows)


def table_training(models: list[dict[str, Any]]) -> pd.DataFrame:
    """Fine-tuning summary from training_metrics.json, where available."""
    rows = []
    for m in models:
        tr = m["train"]
        rt = tr.get("train_runtime_sec")
        rows.append(
            {
                "Backbone": m["label"],
                "Base checkpoint": tr.get("model_name", ""),
                "Train windows": tr.get("n_training_windows"),
                "Train loss": _num(tr.get("train_loss")),
                "Fine-tune time (min)": _num(rt) / 60.0 if rt is not None else np.nan,
            }
        )
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- figures


def _family(m: dict[str, Any]) -> str:
    return FAMILY.get(m["folder"], m["folder"])


def _colors(models: list[dict[str, Any]]) -> list[str]:
    """One colour per backbone: its family's ramp, light -> dark in display order."""
    seen: dict[str, int] = {}
    out = []
    for m in models:
        fam = _family(m)
        ramp = FAMILY_RAMPS.get(fam, ["#2a78d6"])
        i = seen.get(fam, 0)
        seen[fam] = i + 1
        out.append(ramp[min(i, len(ramp) - 1)])
    return out


def _family_colour(fam: str) -> str:
    ramp = FAMILY_RAMPS.get(fam, ["#2a78d6"])
    return ramp[min(2, len(ramp) - 1)]


def _families(models: list[dict[str, Any]]) -> list[str]:
    return list(dict.fromkeys(_family(m) for m in models))


def _offsets(models: list[dict[str, Any]], gap: float) -> np.ndarray:
    """Bar positions in bar units, with an extra ``gap`` between families."""
    pos, x, prev = [], 0.0, None
    for m in models:
        fam = _family(m)
        if prev is not None:
            x += 1.0 + (gap if fam != prev else 0.0)
        pos.append(x)
        prev = fam
    return np.array(pos)


def _params_b(size: str) -> float:
    """Nominal size like '135M' or '7B' in billions (NaN if unknown)."""
    try:
        return float(size[:-1]) / (1000.0 if size.endswith("M") else 1.0)
    except (ValueError, IndexError):
        return float("nan")


def _family_handles(models: list[dict[str, Any]], marker: bool = False) -> list:
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    if marker:
        return [Line2D([], [], ls="", marker="o", ms=8, color=_family_colour(f), label=f) for f in _families(models)]
    return [Patch(color=_family_colour(f), label=f) for f in _families(models)]


def _model_legend(ax, models: list[dict[str, Any]], colors: list[str], extra: list, ncol: int = 4, loc: str = "upper right") -> None:
    """Legend with one column per family block: SmolLM | Gemma | Qwen | others + references."""
    from matplotlib.patches import Patch

    handles = [Patch(color=c, label=m["label"]) for m, c in zip(models, colors)] + extra
    ax.legend(handles=handles, ncol=ncol, loc=loc, fontsize=7, handlelength=1.6, columnspacing=1.2)


def _place_labels(fig, ax, x: np.ndarray, y: np.ndarray, labels: list[str], sizes: np.ndarray) -> None:
    """Label every point without overlaps, trying spots around it, nearest first.

    Points at the same position (ties) share one stacked label. Labels avoid each
    other, every marker (at its drawn size) and the axes edges; a label set away
    from its point gets a thin leader line.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    to_px = ax.transData.transform
    from_px = ax.transData.inverted().transform
    (x0, y0), (x1, y1) = ax.bbox.get_points()

    groups: dict[tuple[float, float], list[int]] = {}
    for i in range(len(x)):
        groups.setdefault((round(float(x[i]), 9), round(float(y[i]), 9)), []).append(i)

    pad = 2.0
    radius = np.sqrt(sizes) / 2 * fig.dpi / 72  # marker radius in pixels
    pts = np.array([to_px((xi, yi)) for xi, yi in zip(x, y)])
    obstacles = [(px - r - pad, py - r - pad, 2 * (r + pad), 2 * (r + pad)) for (px, py), r in zip(pts, radius)]
    placed: list[tuple[float, float, float, float]] = []

    def clear(b: tuple[float, float, float, float]) -> bool:
        lx, ly, w, hh = b
        if lx < x0 + 2 or lx + w > x1 - 2 or ly < y0 + 2 or ly + hh > y1 - 2:
            return False
        return not any(lx < bx + bw and bx < lx + w and ly < by + bh and by < ly + hh
                       for bx, by, bw, bh in obstacles + placed)

    angles = np.deg2rad([0, 180, 25, -25, 155, -155, 50, -50, 130, -130, 75, -75, 105, -105, 90, -90])
    for (gx, gy), members in sorted(groups.items(), key=lambda kv: -kv[0][1]):
        members = sorted(members, key=lambda k: labels[k])
        text = "\n".join(labels[k] for k in members)
        probe = ax.text(0, 0, text, fontsize=7, linespacing=1.15)
        bb = probe.get_window_extent(renderer)
        probe.remove()
        w, h = bb.width + 2 * pad, bb.height + 2 * pad
        px, py = to_px((gx, gy))
        rmax = float(max(radius[k] for k in members))
        r0 = rmax + 3
        spot = None
        for r in r0 + np.array([0, 10, 22, 36, 52, 70, 92, 118, 150, 190]):
            for a in angles:
                c, s = np.cos(a), np.sin(a)
                cx, cy = px + r * c, py + r * s
                lx = cx if c > 0.2 else (cx - w if c < -0.2 else cx - w / 2)
                ly = cy - h / 2 if abs(s) < 0.8 else (cy if s > 0 else cy - h)
                if clear((lx, ly, w, h)):
                    spot = (lx, ly, r)
                    break
            if spot:
                break
        if spot is None:
            spot = (px + r0, py - h / 2, r0)
        lx, ly, r = spot
        placed.append((lx, ly, w, h))
        tx, ty = from_px((lx + pad, ly + h / 2))
        ax.annotate(text, (gx, gy), xytext=(tx, ty), textcoords="data", va="center", ha="left",
                    fontsize=7, color=C_TEXT, zorder=5, linespacing=1.15,
                    bbox={"boxstyle": "square,pad=0.1", "fc": "white", "ec": "none", "alpha": 0.85},
                    arrowprops={"arrowstyle": "-", "color": "#999999", "lw": 0.6, "shrinkA": 0,
                                "shrinkB": rmax * 72 / fig.dpi}
                    if r > r0 + 1 else None)


def fig_roc_auc(models: list[dict[str, Any]]):
    """ROC-AUC per backbone, grouped and coloured by family, with chance (0.5)."""
    with plt.rc_context(STYLE):
        vals = np.array([roc_auc(m) for m in models])
        colors = _colors(models)
        x = _offsets(models, gap=0.6)
        fig, ax = plt.subplots(figsize=(10, 4.6))
        ax.bar(x, vals, width=0.72, color=colors, zorder=3)
        for xi, v in zip(x, vals):
            if np.isfinite(v):
                ax.text(xi, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color=C_TEXT)
        ax.axhline(0.5, color=C_FORECAST, ls="--", lw=1.2, zorder=2)
        from matplotlib.lines import Line2D

        handles = _family_handles(models) + [Line2D([], [], color=C_FORECAST, ls="--", lw=1.2, label="Chance (0.5)")]
        ax.legend(handles=handles, ncol=len(handles), loc="upper left", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels([m["label"] for m in models], rotation=35, ha="right")
        ax.grid(axis="x", visible=False)
        ax.set_xlim(x[0] - 0.9, x[-1] + 0.9)
        ax.set_ylim(0.45, max(0.75, np.nanmax(vals) + 0.05))
        ax.set_ylabel("ROC-AUC")
        ax.set_title("Ranking quality vs Actual LOR")
        fig.tight_layout()
    return fig


def _grouped_bars(ax, models: list[dict[str, Any]], groups: list[list[float]], width: float, gap: float,
                  extra_bars: list[float] | None = None) -> np.ndarray:
    """Draw one cluster of family-grouped bars per group; return the cluster centres."""
    colors = _colors(models)
    off = _offsets(models, gap=gap)
    if extra_bars is not None:
        off = np.append(off, off[-1] + 1.0 + gap)
    off = (off - (off[0] + off[-1]) / 2) * width
    span = off[-1] - off[0] + width
    centres = np.arange(len(groups)) * (span + 4 * width)
    for gi, vals in enumerate(groups):
        ax.bar(centres[gi] + off[: len(models)], vals, width=width, color=colors, edgecolor="white",
               linewidth=0.4, zorder=3)
        if extra_bars is not None:
            ax.bar(centres[gi] + off[-1], extra_bars[gi], width=width, color="white", edgecolor=C_FORECAST,
                   hatch="////", linewidth=0.8, zorder=3)
    ax.set_xlim(centres[0] - span / 2 - 2 * width, centres[-1] + span / 2 + 2 * width)
    ax.grid(axis="x", visible=False)
    return centres


def fig_recall_quantiles(models: list[dict[str, Any]]):
    """Recall at q90/q95/q99 for every backbone, with the Forecast LOR recall line."""
    from matplotlib.lines import Line2D

    base = forecast_recall(models)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        groups = [[at_q(m, q, "recall") for m in models] for q in QUANTILES]
        centres = _grouped_bars(ax, models, groups, width=0.12, gap=0.6)
        extra = []
        if np.isfinite(base):
            ax.axhline(base, color=C_FORECAST, ls="--", lw=1.5, zorder=4)
            extra = [Line2D([], [], color=C_FORECAST, ls="--", lw=1.5, label=f"Forecast LOR ({base:.3f})")]
        _model_legend(ax, models, _colors(models), extra)
        ax.set_xticks(centres)
        ax.set_xticklabels(list(QUANTILES))
        top = np.nanmax([np.nanmax(g) for g in groups] + [base])
        ax.set_ylim(0, top * 1.42)
        ax.set_xlabel("Score quantile threshold")
        ax.set_ylabel("Recall (Actual LOR windows)")
        ax.set_title("Binary recall at quantile operating points")
        fig.tight_layout()
    return fig


def fig_precision_recall_q90(models: list[dict[str, Any]]):
    """Precision vs recall at q90, one point per backbone (size ~ parameters), coloured by family."""
    from matplotlib.lines import Line2D

    base = forecast_recall(models)
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(8, 5.2))
        r = np.array([at_q(m, "q90", "recall") for m in models])
        p = np.array([at_q(m, "q90", "precision") for m in models])
        sizes = np.array([30 + 25 * np.nan_to_num(_params_b(m["size"]), nan=1.0) for m in models])
        order = np.argsort(-sizes, kind="stable")  # big markers first, so small ones stay visible
        ax.scatter(r[order], p[order], s=sizes[order], c=np.array(_colors(models))[order],
                   edgecolor="white", linewidth=1.2, zorder=4)
        handles = _family_handles(models, marker=True)
        if np.isfinite(base):
            ax.axvline(base, color=C_FORECAST, ls="--", lw=1.3, zorder=3)
            handles.append(Line2D([], [], color=C_FORECAST, ls="--", lw=1.3, label=f"Forecast LOR recall ({base:.3f})"))
        ax.legend(handles=handles, loc="upper center")
        ax.set_xlabel("Recall @ q90")
        ax.set_ylabel("Precision @ q90")
        ax.set_title("Operating-point trade-off at the 90th score quantile")
        pad = max((np.nanmax(r) - np.nanmin(r)) * 0.15, 0.02)
        ax.set_xlim(np.nanmin(r) - pad * 2.5, max(np.nanmax(r), base) + pad * 2.2)
        ypad = max((np.nanmax(p) - np.nanmin(p)) * 0.12, 0.001)
        ax.set_ylim(np.nanmin(p) - ypad * 1.5, np.nanmax(p) + ypad)
        fig.tight_layout()
        _place_labels(fig, ax, r, p, [m["label"] for m in models], sizes)
    return fig


def fig_severity_q90(models: list[dict[str, Any]]):
    """Per-severity Actual LOR recall at q90 for every backbone, with Forecast LOR as a hatched bar."""
    from matplotlib.patches import Patch

    sevs = [s for s in SEVERITIES if has_severity(models, s)]
    with plt.rc_context(STYLE):
        fig, ax = plt.subplots(figsize=(11, 4.8))
        groups = [[sev_recall(m, "q90", s) for m in models] for s in sevs]
        fb = [forecast_sev_recall(models, s) for s in sevs]
        centres = _grouped_bars(ax, models, groups, width=0.17, gap=0.6, extra_bars=fb)
        extra = [Patch(facecolor="white", edgecolor=C_FORECAST, hatch="////", label="Forecast LOR")]
        _model_legend(ax, models, _colors(models), extra, ncol=4, loc="upper left")
        q90 = (models[0]["metrics"].get("by_quantile") or {}).get("q90") or {}
        ns = [int(((q90.get("per_severity_recall") or {}).get(s) or {}).get("n") or 0) for s in sevs]
        ax.set_xticks(centres)
        ax.set_xticklabels([f"{s} (n = {n})" for s, n in zip(sevs, ns)])
        top = np.nanmax([np.nanmax(g) for g in groups] + fb)
        ax.set_ylim(0, top * 1.45)
        ax.set_ylabel("Per-severity recall")
        ax.set_title("Severity-stratified Actual LOR recall at q90")
        missing = [s for s in SEVERITIES if s not in sevs]
        if missing:
            fig.text(0.99, 0.005, f"No Actual {', '.join(missing)} windows in the evaluation period.",
                     ha="right", va="bottom", fontsize=7, color="#666666")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def fig_score_distributions(models: list[dict[str, Any]], ncols: int = 4):
    """Per-backbone score histograms (non-LOR vs Actual LOR) with q90/q95/q99 thresholds."""
    usable = [m for m in models if m["scores_path"] is not None]
    nrows = int(np.ceil(len(usable) / ncols))
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 2.25 * nrows), squeeze=False)
        for ax in axes.ravel():
            ax.set_visible(False)
        for i, m in enumerate(usable):
            ax = axes[i // ncols][i % ncols]
            ax.set_visible(True)
            z = np.load(m["scores_path"])
            scores = np.asarray(z["scores"], dtype=np.float64)
            sev = np.asarray(z["actual_sev"], dtype=np.int16)
            has = np.asarray(z["has_label"], dtype=bool) if "has_label" in z.files else np.ones(len(scores), bool)
            scores, sev = scores[has], sev[has]
            lor = sev > 0
            lo, hi = np.quantile(scores, [0.001, 0.999])
            bins = np.linspace(lo, hi, 60)
            ax.hist(scores[~lor], bins=bins, density=True, color=C_NONLOR, alpha=0.8, label="Non-LOR")
            ax.hist(scores[lor], bins=bins, density=True, color=C_LOR, alpha=0.65, label="Actual LOR")
            for q, ls in zip(QUANTILES, ("-", "--", ":")):
                ax.axvline(np.quantile(scores, Q_FLOAT[q]), color=C_FORECAST, ls=ls, lw=1.0, label=q)
            ax.set_title(m["label"])
            ax.set_yticks([])
            ax.grid(False)
            if i + ncols >= len(usable):  # last panel in its column
                ax.set_xlabel("Value-token NLL score")
        handles, labels = axes[0][0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


FIGURES = {
    "fig1_roc_auc": fig_roc_auc,
    "fig2_recall_quantiles": fig_recall_quantiles,
    "fig3_precision_recall_q90": fig_precision_recall_q90,
    "fig4_severity_q90": fig_severity_q90,
    "fig5_score_distributions": fig_score_distributions,
}

TABLES = {
    "table_ranking": table_ranking,
    "table_precision_f1": table_precision_f1,
    "table_severity": table_severity,
    "table_training": table_training,
}


def build_all(results_dir: Path, out_dir: Path, weights_dir: Path | None = None,
              formats: tuple[str, ...] = ("png", "pdf")) -> list[Path]:
    """Write every figure (PNG + PDF) and table (CSV) to ``out_dir``."""
    models = load_models(results_dir, weights_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for name, make in FIGURES.items():
        fig = make(models)
        for ext in formats:
            path = out_dir / f"{name}.{ext}"
            fig.savefig(path)
            written.append(path)
        plt.close(fig)
    for name, make in TABLES.items():
        path = out_dir / f"{name}.csv"
        make(models).to_csv(path, index=False, float_format="%.4f")
        written.append(path)
    return written
