"""Training-free JEV scoring: ask instruct models "is this hour a Lack of Reserve?".

Follows the training-free recipe of LLM-as-Jev (Li & Wagle, 2026; the original Jev is
Almeida, 2026): no fine-tuning, no labels. Each hour is written in real units, the options
"[1] No lack of reserve / [2] Lack of reserve (LOR)" are asked in both orders, the answer
is read from the probability of "1]" and "2]" after the prefill "Best answer: [", and the
score is P(LOR). See src/lortrace/benchmark/jev.py for the text and docs/jev.md for the setup.

  run     Score the hours of a split (GPU). Resumes when run again.
  report  Same metrics as results/baselines.csv: ROC-AUC, AP, and hits, precision and recall
          with as many alarms as the AEMO forecast; also LOR1 and LOR2 hits (CPU).

Everything goes to outputs/jev/. As with the experiments, score 2022 (val) first and look
only at that; score 2023 to July 2024 (test) once, at the end.

Examples:
    uv run python scripts/jev.py run --models Qwen2.5-0.5B-Instruct --limit 200   # quick check
    uv run python scripts/jev.py run                    # both models, 2022
    uv run python scripts/jev.py report
    uv run python scripts/jev.py show --index 0         # print one prompt, to read what the model sees
    uv run python scripts/jev.py run --without curtailment_gap     # leave a feature out of the prompt
    uv run python scripts/jev.py run --split test       # final check
    uv run python scripts/jev.py report --split test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark import jev  # noqa: E402

MODELS = {
    "Qwen2.5-0.5B-Instruct": "unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit",
    "Qwen2.5-7B-Instruct": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",
}
OUT = ROOT / "outputs" / "jev"
DATA_CONFIG = ROOT / "configs" / "models" / "SmolLM2-360M.yaml"  # every config shares the data settings
CHUNK = 256
PERIODS = {"val": "2022", "test": "2023-24"}


def windows(split: str):
    from lortrace.benchmark.config import load_config
    from lortrace.benchmark.preprocessing import load_manifest, load_split

    cfg = load_config(DATA_CONFIG)
    return load_split(cfg, split), load_manifest(cfg)


def variant(without: list[str]) -> str:
    """Part of the file name that says which features the prompt leaves out."""
    return "".join(f"_without_{name}" for name in sorted(set(without)))


def user_messages(data, manifest, i: int, without: list[str] = ()) -> list[str]:
    names = manifest["per_step_features"]
    values = jev.real_units(data["X"][i], names, manifest["scaling"])
    kept = [j for j, name in enumerate(names) if name not in without]
    names, values = [names[j] for j in kept], values[:, kept]
    state = jev.state_text(values, names, data["Wf"][i], manifest["window_features"])
    return [jev.prompt(state, order) for order in jev.ORDERS]


def show(args) -> None:
    data, manifest = windows(args.split)
    i = args.index
    print(f"# hour ending {jev.hour_ending(int(data['end_ts'][i]))} (the date is not shown to the model)\n")
    print(user_messages(data, manifest, i, args.without)[0])
    print(f"\n# assistant turn is prefilled with: {jev.PREFILL!r}")


def answer_ids(tokenizer, text: str) -> tuple[list[int], list[list[int]]]:
    """Token ids of the prefilled prompt and of each answer "k]" that follows it."""
    base = tokenizer(text, add_special_tokens=False)["input_ids"]
    answers = []
    for k in range(1, len(jev.OPTIONS) + 1):
        full = tokenizer(text + f"{k}]", add_special_tokens=False)["input_ids"]
        if full[: len(base)] != base:
            raise SystemExit("the answer changes how the prompt is tokenized; cannot read it")
        answers.append(full[len(base):])
    return base, answers


def score_model(name: str, split: str, limit: int | None, without: list[str] = ()) -> None:
    import os

    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    import torch
    from tqdm import tqdm
    from unsloth import FastLanguageModel

    data, manifest = windows(split)
    n = len(data["X"]) if limit is None else min(limit, len(data["X"]))
    first = "" if limit is None else f"_first{n}"
    path = OUT / name / f"{split}{variant(without)}{first}_scores.npz"
    logp = np.full((n, len(jev.ORDERS), len(jev.OPTIONS)), np.nan)
    if path.is_file():
        with np.load(path) as z:
            if len(z["logp"]) == n:
                logp = z["logp"]
    todo = np.flatnonzero(np.isnan(logp).any(axis=(1, 2)))
    if not len(todo):
        print(f"{name} {split}: done -> {path}")
        return

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODELS[name], max_seq_length=4096, dtype=None, load_in_4bit=True,
        use_exact_model_name=True)  # load the repo named in MODELS, not a substitute
    FastLanguageModel.for_inference(model)
    device = next(model.parameters()).device
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        np.savez(path, logp=logp, scores=jev.lor_probability(logp), end_ts=data["end_ts"][:n],
                 actual_sev=data["actual_sev"][:n], forecast_sev=data["forecast_sev"][:n])

    for count, i in enumerate(tqdm(todo, desc=f"{name} {split}", unit="hour"), 1):
        for o, message in enumerate(user_messages(data, manifest, i, without)):
            text = tokenizer.apply_chat_template([{"role": "user", "content": message}],
                                                 tokenize=False, add_generation_prompt=True) + jev.PREFILL
            base, answers = answer_ids(tokenizer, text)
            seqs = [base + a for a in answers]
            width = max(map(len, seqs))
            ids = torch.full((len(seqs), width), pad, dtype=torch.long)
            mask = torch.zeros_like(ids)
            for r, s in enumerate(seqs):
                ids[r, : len(s)] = torch.tensor(s)
                mask[r, : len(s)] = 1
            with torch.no_grad():
                out = model(input_ids=ids.to(device), attention_mask=mask.to(device))
            for r, a in enumerate(answers):
                # Logits at position t predict token t + 1; keep only the answer's positions.
                rows = out.logits[r, len(base) - 1 : len(base) - 1 + len(a)].float().log_softmax(-1)
                logp[i, o, r] = rows[torch.arange(len(a)), torch.tensor(a, device=rows.device)].sum().item()
        if count % CHUNK == 0:
            save()
    save()
    print(f"{name} {split}: {n} hours -> {path}")


def run(args) -> None:
    for name in args.models:
        score_model(name, args.split, args.limit, args.without)


def labels(end_ts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Actual LOR severity and Forecast LOR, corrected, from results/ (as experiments.py does)."""
    with np.load(ROOT / "results" / "SmolLM2-360M" / "val_test_scores.npz") as z:
        rows = pd.Index(z["end_ts"]).get_indexer(end_ts)
        if (rows < 0).any():
            raise SystemExit("JEV windows and released windows do not line up")
        return z["actual_sev"][rows], z["forecast_sev"][rows] > 0


def report(args) -> None:
    rows, full = [], {}
    for name in MODELS:
        # The full prompt first, then the prompts with a feature left out.
        for path in [OUT / name / f"{args.split}_scores.npz",
                     *sorted((OUT / name).glob(f"{args.split}_without_*_scores.npz"))]:
            if not path.is_file() or "_first" in path.stem:
                continue
            left_out = path.stem[len(args.split):-len("_scores")].replace("_without_", " without ")
            with np.load(path) as z:
                scores, end_ts, logp = z["scores"], z["end_ts"], z["logp"]
            if np.isnan(scores).any():
                print(f"{name}{left_out}: {np.isnan(scores).sum()} hours not scored yet, skipped")
                continue
            sev, forecast = labels(end_ts)
            positive, n_alarms = sev > 0, int(forecast.sum())
            flagged = bl.flag_top(scores, n_alarms)
            p_first = np.exp(logp[:, :, 0] - np.logaddexp(logp[:, :, 0], logp[:, :, 1]))
            if not left_out:
                full[name] = scores
            same = pd.Series(scores).corr(pd.Series(full[name]), method="spearman") if name in full else np.nan
            rows.append({"period": PERIODS.get(args.split, args.split), "method": f"JEV {name}{left_out}",
                         **bl.score_metrics(scores, positive, n_alarms),
                         "lor1_hits": int((flagged & (sev == 1)).sum()),
                         "lor2_hits": int((flagged & (sev == 2)).sum()),
                         "mean_p_lor": float(scores.mean()),
                         "p_first_option": float(p_first.mean()),  # far from 0.5 = the model leans on order
                         "rank_corr_with_full": float(same)})
    if not rows:
        raise SystemExit(f"no finished JEV scores for {args.split} in {OUT}")
    table = pd.DataFrame(rows)
    out = OUT / f"summary_{args.split}.csv"
    table.to_csv(out, index=False, float_format="%.6f", lineterminator="\n")
    ref = pd.read_csv(ROOT / "results" / "baselines.csv")
    ref = ref[(ref.period == PERIODS.get(args.split, "")) &
              ref.method.isin(["AEMO forecast", "Lowest surplus", "Isolation Forest", "SmolLM2 360M"])]
    cols = ["method", "roc_auc", "average_precision", "alarms", "hits", "precision", "recall"]
    print(pd.concat([ref[cols], table[cols]]).to_string(index=False, float_format="%.3f"))
    print(table[["method", "lor1_hits", "lor2_hits", "mean_p_lor", "p_first_option", "rank_corr_with_full"]].to_string(index=False, float_format="%.3f"))
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="Score hours (GPU).")
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=list(MODELS))
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--limit", type=int, help="Only the first N hours, for a quick check (separate file).")
    p = sub.add_parser("report", help="Metrics (CPU).")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p = sub.add_parser("show", help="Print the prompt of one hour.")
    p.add_argument("--split", default="val", choices=["val", "test"])
    p.add_argument("--index", type=int, default=0)
    for p in (sub.choices["run"], sub.choices["show"]):
        p.add_argument("--without", nargs="+", default=[], choices=list(jev.LABELS), metavar="FEATURE",
                       help="Leave features out of the prompt (separate file).")
    args = parser.parse_args()
    {"run": run, "report": report, "show": show}[args.command](args)


if __name__ == "__main__":
    main()
