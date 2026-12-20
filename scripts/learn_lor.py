"""Learn from the LOR labels of 2015-2021 and test on later hours.

The released models never see a label. Here the labels of the training years are shown, in
three ways, so that it is clear what the language model adds:

  simple     No language model: logistic regression, extra trees and boosting on the hour's own
             numbers (CPU, minutes).
  extract    Read the training sample and 2022 with a released adapter and keep the hidden state
             after 25, 50, 75 and 100% of the layers (GPU). Resumes when run again.
  probe      A logistic regression on those hidden states, alone and together with the hour's
             numbers (CPU). The depth and the penalty are chosen on 2021.
  finetune   Continue training the adapter itself to tell LOR hours from other hours (GPU).
  report     Every method on the same hours, with as many alarms as the AEMO forecast (CPU).

`simple` and `probe` learn from the same sample: all LOR hours of 2015-2021 and --normal other
hours at random. Nothing is chosen on 2022. Look at 2022 first (--split val, the default);
score 2023 to July 2024 (--split test) once, at the end.

All of these see the hour they judge. The AEMO forecast is made at least an hour ahead.

Everything goes to outputs/learn_lor/.

Examples:
    uv run python scripts/learn_lor.py simple
    uv run python scripts/learn_lor.py extract --models SmolLM2-360M Qwen2.5-7B --batch 16
    uv run python scripts/learn_lor.py probe --models SmolLM2-360M Qwen2.5-7B
    uv run python scripts/learn_lor.py finetune --models SmolLM2-360M Qwen2.5-7B
    uv run python scripts/learn_lor.py report
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import hidden_states as hs  # noqa: E402
from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark import representations as rep  # noqa: E402
from lortrace.benchmark import supervised as sv  # noqa: E402

OUT = ROOT / "outputs" / "learn_lor"
PENALTIES = [0.001, 0.01, 0.1]
PERIODS = {"val": "2022", "test": "2023-24"}


def load(split: str) -> dict[str, np.ndarray]:
    """A split with the corrected labels of results/ for the hours after 2021."""
    from lortrace.benchmark.preprocessing import load_split

    data = dict(load_split(hs.model_config("SmolLM2-360M"), split))
    if split != "train":
        z = hs.released("SmolLM2-360M")
        rows = pd.Index(z["end_ts"]).get_indexer(data["end_ts"])
        if (rows < 0).any():
            raise SystemExit("these windows and the released windows do not line up")
        data["actual_sev"], data["forecast_sev"] = z["actual_sev"][rows], z["forecast_sev"][rows]
        data["released"] = z["scores"][rows]
    return data


def training_rows(train: dict[str, np.ndarray], args) -> np.ndarray:
    return sv.training_sample(train["actual_sev"] > 0, args.normal, args.seed)


def save_scores(name: str, split: str, scores: np.ndarray, data, note: dict) -> None:
    if not np.isfinite(scores).all():
        raise SystemExit(f"{name}: some scores are not finite")
    folder = OUT / "scores" / split
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / f"{name}.npz", scores=scores, end_ts=data["end_ts"])
    (folder / f"{name}.json").write_text(json.dumps(note, indent=2), encoding="utf-8")
    print(f"{name} ({PERIODS[split]}): {json.dumps(note)}", flush=True)


# --------------------------------------------------------------------------- no language model


def simple(args) -> None:
    from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier

    train, data = load("train"), load(args.split)
    rows = training_rows(train, args)
    lor, year = train["actual_sev"][rows] > 0, sv.years(train["end_ts"])[rows]
    A, B = sv.window_features(train)[rows], sv.window_features(data)

    best, table = sv.choose({C: (lambda C=C: sv.logistic(C), A) for C in PENALTIES}, lor, year)
    save_scores("numbers logistic", args.split, sv.logistic(best).fit(A, lor).decision_function(B), data,
                {"C": best, "ap_2021": table[best]})
    for name, build in {
        "numbers extra trees": lambda s: ExtraTreesClassifier(
            400, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=args.jobs, random_state=s),
        "numbers boosting": lambda s: HistGradientBoostingClassifier(
            max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, l2_regularization=1.0,
            max_features=0.5, random_state=s),
    }.items():
        scores = np.mean([build(s).fit(A, lor).predict_proba(B)[:, 1] for s in range(5)], axis=0)
        save_scores(name, args.split, scores, data, {"seeds": 5})


# --------------------------------------------------------------------------- language model


def load_backbone(name: str, training: bool = False):
    """The released adapter without its output layer, its tokenizer and the scoring text format."""
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    from unsloth import FastLanguageModel

    from lortrace.benchmark.preprocessing import load_manifest
    from lortrace.benchmark.serialization import resolve_text_tokenizer, serializer_from_manifest

    cfg = hs.model_config(name)
    adapter = ROOT / "weights" / name / "adapter"
    if not (adapter / "adapter_config.json").is_file():
        raise SystemExit(f"missing adapter: run scripts/download_assets.py --only weights --models {name}")
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter), max_seq_length=cfg.model.max_seq_length, dtype=cfg.model.dtype,
        load_in_4bit=cfg.model.load_in_4bit)
    (FastLanguageModel.for_training if training else FastLanguageModel.for_inference)(model)
    layers = hs.decoder_layers(model)
    # The module that owns the layers returns hidden states and skips the vocabulary output.
    body = next(m for m in model.modules() if getattr(m, "layers", None) is layers)
    return cfg, model, body, layers, resolve_text_tokenizer(tokenizer), serializer_from_manifest(load_manifest(cfg))


def to_batch(sequences, tokenizer, device):
    """Right-padded ids and attention mask, and which tokens are feature values."""
    import torch

    from lortrace.benchmark.scoring import _pad_batch

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    ids, attention, value, _ = _pad_batch(sequences, pad, torch)
    return ids.to(device), attention.to(device), (value == 1).to(device)


def pool(hidden, value):
    """Mean hidden state over each window's value tokens."""
    weight = value.to(hidden.device).unsqueeze(-1).float()
    return (hidden.float() * weight).sum(1) / weight.sum(1)


def extract_one(name: str, split: str, data, rows: np.ndarray, batch: int, limit: int | None) -> None:
    import torch
    from tqdm import tqdm

    if limit is not None:
        rows = rows[:limit]
    folder = OUT / "states" / name
    folder.mkdir(parents=True, exist_ok=True)
    tag = split if limit is None else f"{split}_first{limit}"
    path, meta = folder / f"{tag}.npy", folder / f"{tag}.npz"
    done = np.zeros(len(rows), dtype=bool)
    if path.is_file() and meta.is_file():
        with np.load(meta) as z:
            if not np.array_equal(z["end_ts"], data["end_ts"][rows]):
                raise SystemExit(f"{path} was made with another sample; delete it")
            done = z["done"]
    if done.all():
        print(f"{name} {split}: done -> {path}")
        return

    cfg, model, body, layers, tokenizer, serializer = load_backbone(name)
    device = next(model.parameters()).device
    perm = serializer.random_permutation(np.random.default_rng(cfg.seed))  # the order scoring uses
    state: dict = {}

    def hook(d: int):
        def keep(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            state[d] = pool(h, state["value"]).cpu()  # now: later layers may change h in place
        return keep

    picked = rep.depth_layers(len(layers), hs.DEPTHS)
    handles = [layers[i].register_forward_hook(hook(d)) for d, i in enumerate(picked)]
    states = np.lib.format.open_memmap(path, mode="r+") if path.is_file() and meta.is_file() else None

    def save():
        states.flush()
        np.savez(meta, done=done, rows=rows, end_ts=data["end_ts"][rows])

    todo = np.flatnonzero(~done)
    try:
        bar = tqdm(total=len(todo), desc=f"{name} {split}", unit="win")
        for count, start in enumerate(range(0, len(todo), batch), 1):
            some = todo[start : start + batch]
            ids, attention, state["value"] = to_batch(
                [serializer.to_tokens(data["X"][rows[i]], data["Wf"][rows[i]], perm, tokenizer) for i in some],
                tokenizer, device)
            with torch.no_grad():
                body(input_ids=ids, attention_mask=attention)
            pooled = torch.stack([state[d] for d in range(len(picked))], dim=1).numpy()
            if not np.isfinite(pooled).all():
                raise SystemExit(f"{name}: hidden states are not finite")
            if states is None:
                states = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                                   shape=(len(rows), *pooled.shape[1:]))
            states[some], done[some] = pooled, True
            bar.update(len(some))
            if count % 64 == 0:
                save()
        bar.close()
    finally:
        for h in handles:
            h.remove()
        if states is not None:
            save()
    print(f"{name} {split}: {states.shape} -> {path}")


def free_gpu() -> None:
    import gc

    import torch

    gc.collect()
    torch.cuda.empty_cache()


def extract(args) -> None:
    train, data = load("train"), load(args.split)
    for name in args.models:
        extract_one(name, "train", train, training_rows(train, args), args.batch, args.limit)
        free_gpu()
        extract_one(name, args.split, data, np.arange(len(data["X"])), args.batch, args.limit)
        free_gpu()


def load_states(name: str, split: str, end_ts: np.ndarray) -> np.ndarray:
    folder = OUT / "states" / name
    if not (folder / f"{split}.npz").is_file():
        raise SystemExit(f"run `scripts/learn_lor.py extract --models {name}` first")
    with np.load(folder / f"{split}.npz") as z:
        if not z["done"].all():
            raise SystemExit(f"{name} {split}: {(~z['done']).sum()} hours missing; run extract again")
        if not np.array_equal(z["end_ts"], end_ts):
            raise SystemExit(f"{name} {split}: extracted with another sample")
    return np.load(folder / f"{split}.npy")


def probe(args) -> None:
    train, data = load("train"), load(args.split)
    rows = training_rows(train, args)
    lor, year = train["actual_sev"][rows] > 0, sv.years(train["end_ts"])[rows]
    A, B = sv.window_features(train)[rows], sv.window_features(data)
    for name in args.models:
        H, T = load_states(name, "train", train["end_ts"][rows]), load_states(name, args.split, data["end_ts"])
        for label, join in {"hidden states": False, "hidden states + numbers": True}.items():
            # One classifier per depth and penalty; 2021 decides, then it is fitted on 2015-2021.
            inputs = {d: np.hstack([H[:, i], A]) if join else H[:, i] for i, d in enumerate(hs.DEPTHS)}
            n = min(256, (year < sv.INNER_YEAR).sum() - 1, inputs[hs.DEPTHS[0]].shape[1])
            (depth, C), table = sv.choose(
                {(d, C): (lambda C=C: sv.logistic(C, n), inputs[d]) for d in hs.DEPTHS for C in PENALTIES},
                lor, year)
            i = hs.DEPTHS.index(depth)
            model = sv.logistic(C, n).fit(inputs[depth], lor)
            scores = model.decision_function(np.hstack([T[:, i], B]) if join else T[:, i])
            save_scores(f"{name} {label}", args.split, scores, data,
                        {"depth": depth, "C": C, "ap_2021": table[depth, C]})


# --------------------------------------------------------------------------- fine-tuning with labels


def balanced_batches(lor: np.ndarray, steps: int, batch: int, share: float, rng) -> list[np.ndarray]:
    """Batches in which about ``share`` of the hours are LOR; each group is reshuffled when used up."""
    n_lor = max(1, round(batch * share))

    def stream(rows):
        while True:
            yield from rng.permutation(rows)

    yes, no = stream(np.flatnonzero(lor)), stream(np.flatnonzero(~lor))
    return [np.array([next(yes) for _ in range(n_lor)] + [next(no) for _ in range(batch - n_lor)])
            for _ in range(steps)]


def finetune_one(name: str, args) -> None:
    import torch
    from tqdm import tqdm

    data = load(args.split)
    label = f"{name} fine-tuned on labels"
    if (OUT / "scores" / args.split / f"{label}.npz").is_file() and not args.force:
        print(f"{label}: done")
        return
    train = load("train")
    folder = OUT / "finetuned" / name
    saved = folder / "trained.pt"
    settings = {"steps": args.steps, "batch": args.batch, "lr": args.lr, "lor_share": 0.25,
                "normal": args.normal, "seed": args.seed}
    torch.manual_seed(args.seed)
    cfg, model, body, layers, tokenizer, serializer = load_backbone(name, training=True)
    device = next(model.parameters()).device
    width = model.config.hidden_size if hasattr(model.config, "hidden_size") else model.config.text_config.hidden_size
    head = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Linear(width, 1)).to(device)
    lora = {k: p for k, p in model.named_parameters() if "lora_" in k}
    if not lora:
        raise SystemExit(f"{name}: the adapter has no LoRA weights")
    for k, p in model.named_parameters():
        p.requires_grad_(k in lora)

    def logits(rows, source, perms):
        ids, attention, value = to_batch(
            [serializer.to_tokens(source["X"][i], source["Wf"][i], q, tokenizer) for i, q in zip(rows, perms)],
            tokenizer, device)
        out = body(input_ids=ids, attention_mask=attention)
        return head(pool(out[0], value).to(device)).squeeze(-1)

    if saved.is_file() and not args.force:
        state = torch.load(saved, map_location=device, weights_only=True)
        if state["settings"] != settings:
            raise SystemExit(f"{saved} was trained with other settings; use --force to redo it")
        with torch.no_grad():
            for k, p in lora.items():
                p.copy_(state["lora"][k])
        head.load_state_dict(state["head"])
    else:
        rows = training_rows(train, args)
        rng = np.random.default_rng(args.seed)
        batches = balanced_batches(train["actual_sev"][rows] > 0, args.steps, args.batch, 0.25, rng)
        groups = [{"params": list(lora.values()), "lr": args.lr}, {"params": head.parameters(), "lr": 1e-3}]
        optimizer = torch.optim.AdamW(groups, weight_decay=0.001)
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: min((s + 1) / 5, (args.steps - s) / args.steps))
        bar = tqdm(batches, desc=f"{label}", unit="step")
        average = None
        for rows_in_batch in bar:
            for part in np.array_split(rows_in_batch, int(np.ceil(args.batch / args.micro))):
                chosen = rows[part]
                target = torch.tensor(train["actual_sev"][chosen] > 0, device=device).float()
                perms = [serializer.random_permutation(rng) for _ in chosen]  # as in the released training
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    logits(chosen, train, perms), target, reduction="sum") / args.batch
                loss.backward()
                value = loss.item() * args.batch / len(part)
                average = value if average is None else 0.98 * average + 0.02 * value
            torch.nn.utils.clip_grad_norm_([*lora.values(), *head.parameters()], 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            bar.set_postfix(loss=f"{average:.3f}")
        folder.mkdir(parents=True, exist_ok=True)
        torch.save({"settings": settings, "lora": {k: p.detach().cpu() for k, p in lora.items()},
                    "head": {k: v.cpu() for k, v in head.state_dict().items()}}, saved)

    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)
    head.eval()
    perm = serializer.random_permutation(np.random.default_rng(cfg.seed))
    n = len(data["X"]) if args.limit is None else args.limit
    scores = []
    with torch.no_grad():
        for start in tqdm(range(0, n, args.batch), desc=f"{label} {args.split}", unit="batch"):
            some = np.arange(start, min(n, start + args.batch))
            scores.append(logits(some, data, [perm] * len(some)).float().cpu().numpy())
    scores = np.concatenate(scores)
    if args.limit is not None:
        print(f"{label}: check run, {n} hours, scores {scores.min():.2f} to {scores.max():.2f}; not saved")
        return
    save_scores(label, args.split, scores, data, settings)


def finetune(args) -> None:
    for name in args.models:
        finetune_one(name, args)
        free_gpu()


# --------------------------------------------------------------------------- report


def report(args) -> None:
    data = load(args.split)
    severity, forecast = data["actual_sev"], data["forecast_sev"] > 0
    lor, n = severity > 0, int(forecast.sum())
    from lortrace.benchmark.preprocessing import load_manifest

    names = load_manifest(hs.model_config("SmolLM2-360M"))["per_step_features"]
    scores = {"Lowest surplus (rule)": bl.lowest_surplus(data, names),
              "SmolLM2-360M released score": data["released"]}
    folder = OUT / "scores" / args.split
    for path in sorted(folder.glob("*.npz")):
        with np.load(path) as z:
            if not np.array_equal(z["end_ts"], data["end_ts"]):
                raise SystemExit(f"{path} does not cover these hours")
            scores[path.stem] = z["scores"]
    aemo = lambda rows: forecast[rows]  # noqa: E731
    rows = [{"method": "AEMO forecast", **bl.alarm_metrics(forecast, lor), **sv.hits_by_level(forecast, severity)}]
    for name, s in scores.items():
        point, low, high = sv.recall_difference(sv.top_flagger(s, forecast), aemo, lor, data["end_ts"])
        rows.append({"method": name, **bl.score_metrics(s, lor, n),
                     **sv.hits_by_level(bl.flag_top(s, n), severity),
                     "recall_minus_aemo": point, "low": low, "high": high})
    table = pd.DataFrame(rows).drop(columns="f1")
    table = table[["method", "roc_auc", "average_precision", *[c for c in table if c not in
                                                              ("method", "roc_auc", "average_precision")]]]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"summary_{args.split}.csv"
    table.to_csv(path, index=False, float_format="%.6f", lineterminator="\n")
    pd.set_option("display.width", 200)
    print(f"{PERIODS[args.split]}: {lor.sum()} LOR hours, {n} alarms each. 95% intervals redraw whole weeks.")
    print(table.to_string(index=False, float_format="%.3f"))
    print(f"wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    commands = {"simple": simple, "extract": extract, "probe": probe, "finetune": finetune, "report": report}
    for name in commands:
        p = sub.add_parser(name)
        p.add_argument("--split", choices=list(PERIODS), default="val")
        if name != "report":
            p.add_argument("--normal", type=int, default=8000, help="Training hours without LOR.")
            p.add_argument("--seed", type=int, default=3407)
        if name == "simple":
            p.add_argument("--jobs", type=int, default=-1)
        if name in ("extract", "probe", "finetune"):
            p.add_argument("--models", nargs="+", default=["SmolLM2-360M"], metavar="NAME")
        if name in ("extract", "finetune"):
            p.add_argument("--batch", type=int, default=8)
            p.add_argument("--limit", type=int, help="Only the first hours, as a check.")
        if name == "finetune":
            p.add_argument("--micro", type=int, default=2, help="Hours in memory at once; the batch is split.")
            p.add_argument("--steps", type=int, default=300)
            p.add_argument("--lr", type=float, default=5e-5)
            p.add_argument("--force", action="store_true")
    args = parser.parse_args()
    commands[args.command](args)


if __name__ == "__main__":
    main()
