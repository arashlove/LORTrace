"""Does the likelihood score use what the model knows about supply shortage?

A linear probe finds LOR hours in the hidden states far better than the model's own score
(scripts/hidden_states.py). This test removes the directions the probe uses while the model
reads a window, and scores the window again.

  run      GPU. For every window of the hidden-state sample, score it
             intact      with nothing removed
             shortage    with the directions that find LOR and the lowest surplus removed
             control_i   with as many directions removed, found the same way after shuffling
                         the targets between windows
           after the decoder layer at 25, 50, 75 or 100% of the depth, or after all four.
           The directions are found on half of the weeks and removed in the other half.
  report   CPU. Writes to outputs/removal/<model>/:
             summary.csv   per condition: the score's ROC-AUC for LOR, its rank correlation
                           with the intact score, and what a new probe still finds
             features.csv  mean change of each feature's part of the score

Needs `hidden_states.py sample` and `extract` for the model first. Runs resume.

Examples:
    uv run python scripts/remove_shortage.py run --models SmolLM2-360M --limit 20   # quick check
    uv run python scripts/remove_shortage.py run --models SmolLM2-360M
    uv run python scripts/remove_shortage.py report --models SmolLM2-360M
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

from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark import removal as rm  # noqa: E402

OUT = ROOT / "outputs" / "removal"
PLACES = ["25%", "50%", "75%", "100%", "all"]
SAVE_EVERY = 100


def targets() -> dict[str, np.ndarray]:
    """The sample's windows with what the probes look for, and the half each belongs to."""
    s = hs.load_sample()
    ev, manifest = hs.eval_windows()
    rows = s["index"]
    lor = hs.released(hs.MODELS[0])["actual_sev"][rows] > 0
    surplus = -bl.lowest_surplus(ev, manifest["per_step_features"])[rows]
    when = pd.to_datetime(s["end_ts"])
    weeks = when.to_period("W").astype(str).to_numpy()
    return {"rows": rows, "end_ts": s["end_ts"], "lor": lor, "surplus": surplus, "weeks": weeks,
            "half": rm.split_weeks(weeks, lor), "hour": when.hour.to_numpy(), "month": when.month.to_numpy()}


def conditions(controls: int) -> list[tuple[str, str]]:
    kinds = ["shortage"] + [f"control_{i + 1}" for i in range(controls)]
    return [("intact", "-")] + [(k, p) for k in kinds for p in PLACES]


def find_directions(whole: np.ndarray, t: dict, controls: int, rounds: int, seed: int) -> dict:
    """{(kind, half the directions are for, depth): (mean, Q)}, found on the other half."""
    found = {}
    rng = np.random.default_rng(seed)
    for half in (0, 1):
        fit = np.flatnonzero(t["half"] != half)
        orders = {"shortage": np.arange(len(fit))}
        orders |= {f"control_{i + 1}": rng.permutation(len(fit)) for i in range(controls)}
        for kind, order in orders.items():
            for d in range(whole.shape[1]):
                found[kind, half, d] = rm.directions(whole[fit, d], t["lor"][fit][order],
                                                     t["surplus"][fit][order], rounds)
    return found


def saved_directions(name: str, whole: np.ndarray, t: dict, controls: int, rounds: int, seed: int) -> dict:
    """``find_directions``, kept in a file so that every run and the report use the same ones."""
    path = OUT / name / f"directions_{controls}_{rounds}_{seed}.npz"
    if not path.is_file():
        print(f"{name}: finding the directions (a few minutes, once)", flush=True)
        found = find_directions(whole, t, controls, rounds, seed)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, end_ts=t["end_ts"], **{f"{k}|{h}|{d}|{part}": v for (k, h, d), pair in found.items()
                                             for part, v in zip(("mean", "Q"), pair)})
    with np.load(path) as z:
        if not np.array_equal(z["end_ts"], t["end_ts"]):
            raise SystemExit(f"{path} was made with another sample; delete it")
        keys = {tuple(key.split("|")[:3]) for key in z.files if key != "end_ts"}
        return {(k, int(h), int(d)): (z[f"{k}|{h}|{d}|mean"], z[f"{k}|{h}|{d}|Q"]) for k, h, d in keys}


def run_one(name: str, args) -> None:
    import os

    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

    t = targets()
    hidden = hs.load_hidden([name], t["end_ts"])
    if name not in hidden:
        raise SystemExit(f"run `scripts/hidden_states.py extract --models {name}` first")
    z = hidden[name]
    picked = [int(i) for i in z["layers"]]
    conds = conditions(args.controls)
    n = len(t["rows"]) if args.limit is None else min(args.limit, len(t["rows"]))
    chosen = np.arange(len(t["rows"])) if args.limit is None else np.linspace(0, len(t["rows"]) - 1, n).astype(int)
    path = OUT / name / ("scores.npz" if args.limit is None else f"check{n}_scores.npz")
    settings = np.array([args.controls, args.rounds, args.seed])

    width = z["whole"].shape[-1]
    features = np.full((n, len(conds), 9), np.nan)  # eight features, then hour to battery
    last = np.zeros((n, len(conds), width), dtype=np.float32)
    if path.is_file() and not args.force:
        with np.load(path) as old:
            if not np.array_equal(old["settings"], settings):
                raise SystemExit(f"{path} was made with other settings; use --force to redo it")
            features, last = old["features"], old["last"]
    todo = np.flatnonzero(np.isnan(features).any(axis=(1, 2)))
    if not len(todo):
        print(f"{name}: done -> {path}")
        return
    found = saved_directions(name, z["whole"], t, args.controls, args.rounds, args.seed)

    import torch
    from tqdm import tqdm
    from unsloth import FastLanguageModel

    from lortrace.benchmark.preprocessing import EVAL_SPLIT, load_manifest, load_split
    from lortrace.benchmark.scoring import _causal_lm_logits
    from lortrace.benchmark.serialization import resolve_text_tokenizer, serializer_from_manifest

    cfg = hs.model_config(name)
    manifest = load_manifest(cfg)
    serializer = serializer_from_manifest(manifest)
    data = load_split(cfg, EVAL_SPLIT)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(ROOT / "weights" / name / "adapter"), max_seq_length=cfg.model.max_seq_length,
        dtype=cfg.model.dtype, load_in_4bit=cfg.model.load_in_4bit)
    FastLanguageModel.for_inference(model)
    tokenizer = resolve_text_tokenizer(tokenizer)
    device = next(model.parameters()).device
    perm = serializer.random_permutation(np.random.default_rng(cfg.seed))  # as scoring
    layers = hs.decoder_layers(model)
    head = model.get_output_embeddings()

    # For every half and depth: the mean, and per condition the directions (zeros: remove nothing).
    k = 2 * args.rounds
    plan = {}
    for half in (0, 1):
        for d in range(len(picked)):
            Q = np.zeros((len(conds), width, k), dtype=np.float32)
            for c, (kind, place) in enumerate(conds):
                if kind != "intact" and place in (PLACES[d], "all"):
                    Q[c] = found[kind, half, d][1]
            plan[half, d] = (torch.tensor(found["shortage", half, d][0], dtype=torch.float32, device=device),
                             torch.tensor(Q, device=device))
    state: dict = {}

    def edit(d: int):
        def hook(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output  # (conditions, tokens, width)
            mean, Q = plan[state["half"], d]
            Q = Q[state["rows"]]
            x = h.float()
            x = (x - torch.bmm(torch.bmm(x - mean, Q), Q.transpose(1, 2))).to(h.dtype)
            # Conditions with nothing to remove here keep their exact hidden state.
            touched = Q.abs().amax(dim=(1, 2)) > 0
            x = torch.where(touched[:, None, None], x, h)
            if d == len(picked) - 1:
                state["last"] = x[:, state["value"]].float().mean(dim=1).cpu().numpy()
            return (x, *output[1:]) if isinstance(output, tuple) else x
        return hook

    def only_scored(_module, inputs):
        return (inputs[0][:, state["positions"]],)  # logits only where a value token is predicted

    handles = [layers[i].register_forward_hook(edit(d)) for d, i in enumerate(picked)]
    handles.append(head.register_forward_pre_hook(only_scored))
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        np.savez(path, features=features, last=last, kinds=np.array([c[0] for c in conds]),
                 places=np.array([c[1] for c in conds]), chosen=chosen, end_ts=t["end_ts"][chosen],
                 names=np.array([*manifest["per_step_features"], "window_level"]), settings=settings)

    try:
        for count, row in enumerate(tqdm(todo, desc=name, unit="win"), 1):
            w = t["rows"][chosen[row]]
            seq = serializer.to_tokens(data["X"][w], data["Wf"][w], perm, tokenizer)
            ids = torch.tensor(seq["input_ids"], device=device)
            value = torch.tensor(seq["value_mask"], device=device) == 1
            cols = np.array(seq["col_ids"])
            positions = torch.nonzero(value[1:]).ravel()  # token p + 1 is predicted at p
            labels = ids[positions + 1]
            label_cols = cols[positions.cpu().numpy() + 1]
            state.update(half=int(t["half"][chosen[row]]), value=value, positions=positions)
            for lo in range(0, len(conds), args.batch):
                rows = slice(lo, min(lo + args.batch, len(conds)))
                state["rows"] = rows
                batch = ids.expand(rows.stop - rows.start, -1)
                with torch.no_grad():
                    logits = _causal_lm_logits(model, batch, torch.ones_like(batch)).float()
                if logits.shape[1] != len(positions):
                    raise SystemExit(f"{name}: this model does not compute its logits through its output layer")
                nll = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), labels.expand(len(batch), -1), reduction="none").cpu().numpy()
                for j in range(9):
                    features[row, rows, j] = nll[:, label_cols == (j if j < 8 else -1)].sum(axis=1)
                last[row, rows] = state["last"]
            if count % SAVE_EVERY == 0:
                save()
    finally:
        for h in handles:
            h.remove()
    save()
    released = hs.released(name)["scores"][t["rows"][chosen]]
    gap = np.abs(features[:, 0].sum(axis=1) - released)
    print(f"peak GPU memory {torch.cuda.max_memory_reserved() / 2**30:.1f} GB")
    print(f"{name}: {n} windows -> {path}\nintact score against the released score: "
          f"mean difference {gap.mean():.2f}, mean score {released.mean():.1f}")


def run(args) -> None:
    for name in args.models:
        run_one(name, args)


# --------------------------------------------------------------------------- report


def new_probe(H: np.ndarray, t: dict) -> tuple[float, float]:
    """What a new probe finds, fitted and tested inside one half at a time (mean of the two).

    Windows of one half had the same directions removed, and neither those directions nor
    their own removal was fitted on them.
    """
    out = [hs.probe_scores(H[t["half"] == h], t["lor"][t["half"] == h], t["surplus"][t["half"] == h],
                           t["weeks"][t["half"] == h]) for h in (0, 1)]
    return tuple(np.mean(out, axis=0))


def by_week(scores: np.ndarray, others: np.ndarray, t: dict, draws: int, seed: int = 0) -> tuple[float, float]:
    """95% interval for ROC-AUC(scores) - mean ROC-AUC(others), drawing whole weeks again."""
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(seed)
    members = [np.flatnonzero(t["weeks"] == w) for w in np.unique(t["weeks"])]
    diffs = []
    for _ in range(draws):
        i = np.concatenate([members[m] for m in rng.integers(len(members), size=len(members))])
        if 0 < t["lor"][i].sum() < len(i):
            diffs.append(roc_auc_score(t["lor"][i], scores[i])
                         - np.mean([roc_auc_score(t["lor"][i], o[i]) for o in others]))
    return tuple(np.percentile(diffs, [2.5, 97.5]))


def report_one(name: str, args) -> None:
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score

    t = targets()
    path = OUT / name / "scores.npz"
    if not path.is_file():
        raise SystemExit(f"{name}: no scores yet")
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}
    if np.isnan(z["features"]).any():
        raise SystemExit(f"{name}: the run is not finished")
    controls, rounds, seed = (int(v) for v in z["settings"])
    whole = hs.load_hidden([name], t["end_ts"])[name]["whole"]
    found = saved_directions(name, whole, t, controls, rounds, seed)
    total = z["features"].sum(axis=2)
    conds = list(zip(z["kinds"], z["places"]))

    table = []
    for c, (kind, place) in enumerate(conds):
        row = {"removed": kind, "after_layer": place, "mean_score": total[:, c].mean(),
               "rank_corr_with_intact": spearmanr(total[:, c], total[:, 0])[0],
               "score_lor_roc_auc": roc_auc_score(t["lor"], total[:, c])}
        if place in PLACES[:4]:
            d = PLACES.index(place)
            H = whole[:, d].astype(np.float64)
            left = H.copy()
            for half in (0, 1):
                m = t["half"] == half
                left[m] = rm.remove(H[m], *found[kind, half, d])
            row["variance_removed"] = ((H - left) ** 2).sum() / ((H - H.mean(axis=0)) ** 2).sum()
            row["probe_before"] = new_probe(H, t)[0]
            row["probe_after"], row["surplus_r2_after"] = new_probe(left, t)
        row["last_layer_probe"], row["last_layer_surplus_r2"] = new_probe(z["last"][:, c], t)
        if kind == "shortage":
            others = [total[:, i] for i, (k, p) in enumerate(conds) if k.startswith("control") and p == place]
            row["auc_minus_control"] = row["score_lor_roc_auc"] - np.mean([roc_auc_score(t["lor"], o) for o in others])
            row["ci_low"], row["ci_high"] = by_week(total[:, c], np.array(others), t, args.draws)
        table.append(row)
    table = pd.DataFrame(table)

    change = (z["features"] - z["features"][:, :1]).mean(axis=0)
    features = pd.DataFrame(change, columns=z["names"])
    features.insert(0, "after_layer", z["places"])
    features.insert(0, "removed", z["kinds"])
    for label, df in (("summary", table), ("features", features)):
        df.to_csv(OUT / name / f"{label}.csv", index=False, float_format="%.6f", lineterminator="\n")
    time_only = np.column_stack([pd.get_dummies(t[c]).to_numpy(float) for c in ("hour", "month")])
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\n== {name} ==\n{table.to_string(index=False, float_format='%.3f', na_rep='')}")
    print(f"\nmean change of each feature's part of the score\n{features.to_string(index=False, float_format='%.2f')}")
    print(f"\na probe that sees only the hour and month: ROC-AUC {new_probe(time_only, t)[0]:.3f}, "
          f"surplus R2 {new_probe(time_only, t)[1]:.3f}")
    print(f"wrote {OUT / name}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run", help="Score with the directions removed (GPU).")
    p.add_argument("--models", nargs="+", default=["SmolLM2-360M"], metavar="NAME")
    p.add_argument("--controls", type=int, default=2, help="Shuffled controls.")
    p.add_argument("--rounds", type=int, default=8, help="Each round removes two directions.")
    p.add_argument("--batch", type=int, default=4, help="Conditions per forward pass.")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--limit", type=int, help="Only N windows, for a quick check (separate file).")
    p.add_argument("--force", action="store_true")
    p = sub.add_parser("report", help="Compare the conditions (CPU).")
    p.add_argument("--models", nargs="+", default=["SmolLM2-360M"], metavar="NAME")
    p.add_argument("--draws", type=int, default=1000)
    args = parser.parse_args()
    for name in args.models if args.command == "report" else []:
        report_one(name, args)
    if args.command == "run":
        run(args)


if __name__ == "__main__":
    main()
