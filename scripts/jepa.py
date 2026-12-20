"""Early warning: is an LOR coming in the next hours? A small JEPA against simple methods.

The models see only hours that are over and predict the hours after them, as a real forecast
does. For every hour the last --context hours are read, and the chance of an LOR within the next
1, 2, ... 24 hours comes out.

  JEPA            Pretrained without labels on 2015-2021, then frozen; only the predictor and a
                  small head learn from the LOR labels (after HEPA, arXiv 2605.11130).
  Same network    The same encoder, predictor and head trained on the labels from the start. If it
                  does as well, pretraining added nothing.
  Logistic        One logistic regression per horizon on the numbers of recent hours.
  Surplus now     The lowest surplus of the last hour; nothing is fitted.

The number of epochs and the penalty are chosen on 2021, then each model is fitted again on
2015-2021. Each network is trained with several seeds. Look at 2022 first; use --split test once,
at the end. Everything goes to outputs/jepa/.

Examples:
    uv run python scripts/jepa.py run --seeds 1 --pretrain-epochs 2 --epochs 2 --tag check   # quick check
    uv run python scripts/jepa.py run
    uv run python scripts/jepa.py report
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

from learn_lor import PERIODS, load  # noqa: E402
from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark import supervised as sv  # noqa: E402

OUT = ROOT / "outputs" / "jepa"
K = 24
HORIZONS = [1, 3, 6, 12, 24]


def timeline(split: str) -> dict[str, np.ndarray]:
    """2015 up to the end of ``split`` on one hourly grid, with the AEMO forecast."""
    from lortrace.benchmark.jepa import hourly_grid

    parts = [load(s) for s in ("train", "val", "test")[: {"val": 2, "test": 3}[split]]]
    joined = {k: np.concatenate([p[k] for p in parts]) for k in ("X", "Wf", "end_ts", "actual_sev", "forecast_sev")}
    if (np.diff(joined["end_ts"]) <= 0).any():
        raise SystemExit("the splits overlap")
    grid = hourly_grid(joined)
    at = (joined["end_ts"] - joined["end_ts"][0]) // 3_600_000_000_000
    forecast = np.zeros(len(grid["end_ts"]), dtype=bool)
    forecast[at] = joined["forecast_sev"] > 0
    return {**grid, "forecast": forecast, "year": sv.years(grid["end_ts"]), "rows": at, "data": joined}


def positions(line, context: int, split: str) -> dict[str, np.ndarray]:
    """Hours t from which to predict. Every predicted hour stays inside its own period."""
    year, n = line["year"], len(line["year"])
    ok = np.arange(n) >= context - 1

    def inside(first: int, last: int, ahead: int) -> np.ndarray:
        t = np.flatnonzero(ok)
        t = t[t + ahead < n]
        return t[(year[t + 1] >= first) & (year[t + ahead] <= last)]

    # Evaluation starts at the hour before the period, so that its first hour is predicted too.
    first, last = {"val": (2022, 2022), "test": (2023, 2024)}[split]
    return {"fit": inside(2015, 2020, K), "check": inside(2021, 2021, K), "all": inside(2015, 2021, K),
            "next_hour": inside(first, last, 1), "evaluate": inside(first, last, K)}


def recent_numbers(line) -> np.ndarray:
    """What the logistic regression reads at hour t: this hour, 1, 2, 3 and 23 hours before."""
    data = line["data"]
    features = np.zeros((len(line["year"]), sv.window_features(data).shape[1]), dtype=np.float32)
    features[line["rows"]] = sv.window_features(data)
    out = []
    for lag in (0, 1, 2, 3, 23):
        shifted = np.zeros_like(features)
        shifted[lag:] = features[: len(features) - lag]
        out.append(shifted if lag == 0 else shifted[:, :-5])  # the clock only once
    return np.hstack(out)


def mean_ap(p: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score

    return float(np.mean([average_precision_score(y[:, h - 1], p[:, h - 1]) for h in HORIZONS]))


def networks(line, spots, y, args, seed: int) -> dict[str, np.ndarray]:
    """P(event within 1..K hours) at ``next_hour`` for the JEPA and the same network from scratch."""
    import torch

    from lortrace.benchmark import jepa

    device = args.device
    tokens = torch.tensor(line["tokens"], device=device)
    Y = torch.tensor(y, device=device, dtype=torch.float32)
    t = {k: torch.tensor(v, device=device) for k, v in spots.items()}
    L = args.context
    first = 0

    def probability(forward, inputs):
        with torch.no_grad():
            return 1 - torch.cat([forward(part) for part in inputs.split(2048)]).exp().cpu().numpy()

    def jepa_model(rows: str, epochs: int, check_rows: str | None):
        last = int(spots[rows][-1]) + K
        encoder, predictor, history = jepa.pretrain(tokens, first, last, L, K, args.pretrain_epochs, args.batch, seed)
        encoder.requires_grad_(False)
        head = jepa.Head(predictor).to(device)
        h = jepa.states(encoder, tokens, t[rows], L)
        check = None
        if check_rows:
            h_check = jepa.states(encoder, tokens, t[check_rows], L)
            check = lambda: mean_ap(probability(head, h_check), y[spots[check_rows]])  # noqa: E731
        notes = jepa.fit_events(h, Y[t[rows]], head, list(head.parameters()), epochs, args.batch, 1e-3, check)
        return encoder, head, notes, history

    def scratch_model(rows: str, epochs: int, check_rows: str | None):
        torch.manual_seed(seed)
        encoder = jepa.Encoder(tokens.shape[1]).to(device)
        head = jepa.Head(jepa.Predictor(K=K)).to(device)
        forward = lambda spot: head(encoder.past(jepa.contexts(tokens, spot, L)))  # noqa: E731
        check = None
        if check_rows:
            def check():
                encoder.eval()
                p = probability(forward, t[check_rows])
                encoder.train()
                return mean_ap(p, y[spots[check_rows]])
        parameters = [*encoder.parameters(), *head.parameters()]
        notes = jepa.fit_events(t[rows], Y[t[rows]], forward, parameters, epochs, args.batch, 3e-4, check)
        encoder.eval()
        return forward, notes

    out = {}
    _, _, notes, history = jepa_model("fit", args.epochs, "check")
    best = int(np.argmax(notes)) + 1
    print(f"  seed {seed} JEPA: pretraining match {history[0][0]:.2f} -> {history[-1][0]:.2f}, spread "
          f"{history[0][1]:.2f} -> {history[-1][1]:.2f}; {best} epochs, 2021 AP {max(notes):.3f}", flush=True)
    encoder, head, _, _ = jepa_model("all", best, None)
    out["JEPA"] = probability(head, jepa.states(encoder, tokens, t["next_hour"], L))
    _, notes = scratch_model("fit", args.scratch_epochs, "check")
    best = int(np.argmax(notes)) + 1
    print(f"  seed {seed} same network: {best} epochs, 2021 AP {max(notes):.3f}", flush=True)
    forward, _ = scratch_model("all", best, None)
    out["Same network, no pretraining"] = probability(forward, t["next_hour"])
    return out


def simple(line, spots, y) -> dict[str, np.ndarray]:
    from lortrace.benchmark.preprocessing import load_manifest

    import hidden_states as hs

    features, goal = recent_numbers(line), spots["next_hour"]
    names = load_manifest(hs.model_config("SmolLM2-360M"))["per_step_features"]
    surplus = np.full(len(line["year"]), -np.inf)
    surplus[line["rows"]] = bl.lowest_surplus(line["data"], names)
    surplus = pd.Series(surplus).replace(-np.inf, np.nan).ffill().to_numpy()  # a missing hour: the last one known
    out = {"Surplus now": np.repeat(surplus[goal][:, None], K, axis=1)}
    logistic = np.full((len(goal), K), np.nan)
    rows, year = spots["all"], line["year"][spots["all"] + 1]
    for h in HORIZONS:
        target = y[rows, h - 1]
        C, table = sv.choose({C: (lambda C=C: sv.logistic(C), features[rows]) for C in (0.001, 0.01, 0.1)},
                             target, year)
        logistic[:, h - 1] = sv.logistic(C).fit(features[rows], target).decision_function(features[goal])
        print(f"  logistic, {h:2d} hours: C {C}, 2021 AP {table[C]:.3f}", flush=True)
    out["Logistic on recent hours"] = logistic
    return out


def run(args) -> None:
    import torch

    from lortrace.benchmark.jepa import event_within

    args.device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    line = timeline(args.split)
    spots = positions(line, args.context, args.split)
    y = event_within(line["severity"] > 0, K)
    print(f"{len(spots['all'])} training hours, {len(spots['next_hour'])} hours to predict, "
          f"{(~line['present']).sum()} missing hours; {args.device}", flush=True)
    folder = OUT / f"{args.split}{'_' + args.tag if args.tag else ''}"
    folder.mkdir(parents=True, exist_ok=True)

    def save(name, p):
        np.savez(folder / f"{name}.npz", p=p, t=spots["next_hour"], end_ts=line["end_ts"][spots["next_hour"]])

    for name, p in simple(line, spots, y).items():
        save(name, p)
    for seed in range(args.seeds):
        paths = [folder / f"{name} (seed {seed}).npz" for name in ("JEPA", "Same network, no pretraining")]
        if all(p.is_file() for p in paths) and not args.force:
            print(f"  seed {seed}: done")
            continue
        for name, p in networks(line, spots, y, args, seed).items():
            save(f"{name} (seed {seed})", p)
    print(f"wrote {folder}")


def report(args) -> None:
    from sklearn.metrics import average_precision_score, roc_auc_score

    from lortrace.benchmark.jepa import event_within

    folder = OUT / f"{args.split}{'_' + args.tag if args.tag else ''}"
    line = timeline(args.split)
    y = event_within(line["severity"] > 0, K)
    found: dict[str, list[np.ndarray]] = {}
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as z:
            found.setdefault(path.stem.split(" (seed")[0], []).append(z["p"])
            t = z["t"]
    if not found:
        raise SystemExit("nothing to report: run `scripts/jepa.py run` first")
    goal = t + 1
    keep = line["present"][goal]  # hours AEMO and the other scripts are scored on
    goal = goal[keep]
    severity, forecast = line["severity"][goal], line["forecast"][goal]
    lor = severity > 0
    n = int(forecast.sum())

    rows = [{"method": "AEMO forecast", "seeds": 1, **bl.alarm_metrics(forecast, lor),
             **sv.hits_by_level(forecast, severity)}]
    for name, runs in found.items():
        each = [{**bl.score_metrics(p[keep, 0], lor, n), **sv.hits_by_level(bl.flag_top(p[keep, 0], n), severity)}
                for p in runs]
        mean = pd.DataFrame(each).mean()
        point, low, high = sv.recall_difference(sv.top_flagger(np.mean([p[keep, 0] for p in runs], axis=0), forecast),
                                                lambda r: forecast[r], lor, line["end_ts"][goal])
        rows.append({"method": name, "seeds": len(runs), **mean, "hits_sd": np.std([e["hits"] for e in each]),
                     "average_of_seeds_recall_minus_aemo": point, "low": low, "high": high})
    next_hour = pd.DataFrame(rows).drop(columns="f1")

    last = t + K < len(line["year"])
    last[last] = line["year"][t[last] + K] <= {"val": 2022, "test": 2024}[args.split]
    rows = []
    for name, runs in found.items():
        for h in HORIZONS:
            target = y[t[last], h - 1]
            rows.append({"method": name, "within_hours": h, "share_of_hours": target.mean(),
                         "roc_auc": np.mean([roc_auc_score(target, p[last, h - 1]) for p in runs]),
                         "average_precision": np.mean([average_precision_score(target, p[last, h - 1]) for p in runs])})
    horizons = pd.DataFrame(rows)

    pd.set_option("display.width", 220)
    print(f"{PERIODS[args.split]}, the next hour: {lor.sum()} LOR hours, {n} alarms each")
    print(next_hour.to_string(index=False, float_format="%.3f"))
    print("\nan LOR within the next hours (average precision; guessing gives the share of hours)")
    ap = horizons.pivot(index="method", columns="within_hours", values="average_precision")
    ap.loc["(guessing)"] = horizons.groupby("within_hours").share_of_hours.first()
    print(ap.sort_index().to_string(float_format="%.3f"))
    print("\nROC-AUC")
    print(horizons.pivot(index="method", columns="within_hours", values="roc_auc").to_string(float_format="%.3f"))
    for name, table in {"next_hour": next_hour, "horizons": horizons}.items():
        table.to_csv(folder / f"{name}.csv", index=False, float_format="%.6f", lineterminator="\n")
    print(f"wrote {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("--split", choices=list(PERIODS), default="val")
        p.add_argument("--tag", default="", help="Keep a run apart from the main one.")
    p = sub.choices["run"]
    p.add_argument("--context", type=int, default=48, help="Past hours the networks read.")
    p.add_argument("--seeds", type=int, default=5)
    p.add_argument("--pretrain-epochs", type=int, default=20)
    p.add_argument("--epochs", type=int, default=20, help="Most epochs for the JEPA's head.")
    p.add_argument("--scratch-epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--device", default="")
    p.add_argument("--force", action="store_true")
    args = parser.parse_args()
    {"run": run, "report": report}[args.command](args)


if __name__ == "__main__":
    main()
