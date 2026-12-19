"""Follow-up experiments on three backbones, kept apart from the main results.

  features  Released adapter, score saved per feature. Compares the full score with the
            score without the curtailment gap. No training.
  control   Retrained with the unchanged recipe. Compare no-gap and no-lor with this run,
            not with the released adapters, which were trained on other hardware.
  no-gap    Retrained without the curtailment gap in the text.
  no-lor    Retrained on the same windows, except that those within an hour of an Actual
            LOR are swapped for normal ones. This uses labels, so it is semi-supervised.

Everything is written to outputs/experiments/<experiment>/<model>/. Nothing in weights/ or in
the main results is changed; the final tables are in results/experiments/. 2022 is scored first, for making choices; score 2023-24 once, at the end.
Interrupted runs resume when the same command is run again.

Examples:
    uv run python scripts/experiments.py prepare                 # once, before parallel runs
    uv run python scripts/experiments.py run --experiments features --models SmolLM2-360M
    uv run python scripts/experiments.py run --experiments control no-gap no-lor
    uv run python scripts/experiments.py report
    uv run python scripts/experiments.py run --split test       # final check
    uv run python scripts/experiments.py report --split test
    uv run python scripts/experiments.py report --out results/experiments   # final tables
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lortrace.benchmark import baselines as bl  # noqa: E402

MODELS = ["SmolLM2-360M", "gemma-3-270m", "Qwen2.5-0.5B"]
EXPERIMENTS = ["features", "control", "no-gap", "no-lor"]
EXTRA = ["longer"]  # run by hand (docs/experiments.md); reported when its scores exist
GAP = "curtailment_gap"
OUT = "outputs/experiments"


def build_config(experiment: str, model: str) -> dict:
    """The backbone's config with only the settings this experiment changes."""
    cfg = yaml.safe_load((ROOT / "configs" / "models" / f"{model}.yaml").read_text(encoding="utf-8"))
    run = f"{OUT}/{experiment}/{model}"
    cfg["artifacts"].update(
        processed_dir=f"{OUT}/no-gap/processed" if experiment == "no-gap" else "outputs/processed",
        model_dir=f"weights/{model}" if experiment == "features" else f"{run}/model",
        scores_dir=f"{run}/scores",
        evaluation_dir=f"{run}/evaluation",
    )
    cfg["scoring"]["feature_wise"] = True
    if experiment == "no-gap":
        cfg["features"]["per_step"].remove(GAP)
        del cfg["features"]["descriptions"][GAP]
    if experiment == "no-lor":
        cfg["training"].update(setting="semi_supervised", keep_unsupervised_sample=True)
    return cfg


def step(script: str, *args: str) -> None:
    print(f"  -> {script} {' '.join(args)}", flush=True)
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / script), *args], cwd=ROOT)


def write_config(experiment: str, model: str) -> tuple[dict, Path]:
    cfg = build_config(experiment, model)
    path = ROOT / OUT / experiment / model / "config.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("# Written by scripts/experiments.py\n" + yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg, path


def preprocess(cfg: dict, path: Path) -> None:
    # data_quality.json is written last, so it marks a finished run.
    if not (ROOT / cfg["artifacts"]["processed_dir"] / "data_quality.json").is_file():
        step("preprocess.py", "--config", str(path))


def run(experiment: str, model: str, split: str) -> None:
    print(f"\n=== {experiment} / {model} ({split}) ===", flush=True)
    cfg, path = write_config(experiment, model)
    config = ("--config", str(path))
    preprocess(cfg, path)
    model_dir = ROOT / cfg["artifacts"]["model_dir"]
    if experiment == "features":
        if not (model_dir / "adapter" / "adapter_config.json").is_file():
            raise SystemExit(f"missing adapter: run scripts/download_assets.py --only weights --models {model}")
    elif not (model_dir / "training_metrics.json").is_file():  # written last, so it marks a finished run
        step("train.py", *config)
    step("score.py", *config, "--split", split)


def current_labels(model: str, end_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Actual and Forecast LOR of these windows from results/, not those saved when scoring ran."""
    with np.load(ROOT / "results" / model / "val_test_scores.npz") as z:
        rows = pd.Index(z["end_ts"]).get_indexer(end_ts)
        if (rows < 0).any():
            raise SystemExit(f"{model}: scores and released windows do not line up")
        return z["actual_sev"][rows] > 0, z["forecast_sev"][rows] > 0


def report(experiments: list[str], models: list[str], split: str, out: str = OUT) -> None:
    summary, features = [], []
    for model in models:
        for experiment in experiments:
            folder = ROOT / OUT / experiment / model
            path = folder / "scores" / f"{split}_scores.npz"
            if not path.is_file():
                continue
            with np.load(path) as z:
                s = {k: z[k] for k in z.files}
            if np.isnan(s["scores"]).any():
                print(f"{experiment}/{model}: scoring not finished, skipped")
                continue
            positive, forecast = current_labels(model, s["end_ts"])
            n = int(forecast.sum())
            scores = {experiment: s["scores"]}
            if experiment == "features":
                cfg = yaml.safe_load((folder / "config.yaml").read_text(encoding="utf-8"))
                names = cfg["features"]["per_step"]
                parts = dict(zip(names, s["feature_scores"].T))
                parts["calendar and battery"] = s["scores"] - s["feature_scores"].sum(axis=1)
                scores = {"released adapter": s["scores"],
                          "released adapter, gap not counted": s["scores"] - parts[GAP]}
                false_alarm = bl.flag_top(s["scores"], n) & ~positive
                for name, part in parts.items():
                    features.append({
                        "model": model, "feature": name,
                        "roc_auc_alone": bl.score_metrics(part, positive, n)["roc_auc"],
                        "share_all": part.sum() / s["scores"].sum(),
                        "share_false_alarms": part[false_alarm].sum() / s["scores"][false_alarm].sum(),
                    })
            for name, value in scores.items():
                summary.append({"model": model, "run": name, "lor_hours": int(positive.sum()), **bl.score_metrics(value, positive, n)})
    if not summary:
        raise SystemExit(f"No finished {split} scores in {OUT}/.")
    for name, rows in (("summary", summary), ("features", features)):
        if rows:
            table = pd.DataFrame(rows)
            path = ROOT / out / f"{name}_{split}.csv"
            path.parent.mkdir(parents=True, exist_ok=True)
            table.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
            print(f"\n{table.to_string(index=False, float_format='%.3f')}\nwrote {path.relative_to(ROOT).as_posix()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["prepare", "run", "report"])
    parser.add_argument("--experiments", nargs="+", choices=EXPERIMENTS, help="Default: all.")
    parser.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    parser.add_argument("--split", choices=["val", "test"], default="val", help="val = 2022, test = 2023 to July 2024.")
    parser.add_argument("--out", default=OUT, help=f"report: folder for the tables (default: {OUT}).")
    args = parser.parse_args()
    if args.action == "report":
        report(args.experiments or EXPERIMENTS + EXTRA, args.models, args.split, args.out)
        return
    if args.action == "prepare":
        for experiment in ("control", "no-gap"):  # the two versions of the windows
            preprocess(*write_config(experiment, MODELS[0]))
        return
    for experiment in args.experiments or EXPERIMENTS:
        for model in args.models:
            run(experiment, model, args.split)
    print(f"\nDone. Next: scripts/experiments.py report --split {args.split}")


if __name__ == "__main__":
    main()
