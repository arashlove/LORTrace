"""Compare what six backbones hold inside: two sizes from each of three families.

  sample   Choose the windows, the same for every model: every Actual LOR, the hours the six
           models agree are most suspicious but are not LOR (false alarms), and normal hours
           at random. CPU.
  extract  Read each window with the released adapter, exactly as scoring does, and keep the
           hidden state after the decoder layers at 25, 50, 75 and 100% of the depth. Each
           window becomes one vector per depth (mean over its value tokens), plus one for the
           curtailment gap tokens alone. GPU; nothing is trained or scored.
  analyze  CPU. Writes to outputs/hidden/:
             geometry.csv     per model and depth: share of energy that differs between
                              windows, effective rank and mean cosine (the measures of SADL,
                              Sun et al., 2026)
             similarity.csv   per pair of models and depth: linear CKA and SVCCA, for the
                              whole window and for the curtailment gap tokens
             probes.csv       per model and depth: how well a linear probe on the hidden
                              states finds LOR hours and the lowest surplus, next to the
                              model's own score on the same windows
             fig_similarity.png, fig_geometry.png

The probes read hours from other weeks than the ones they are tested on (5 folds, grouped
by week). Surplus is in the input text, so a probe that finds it shows the information
survives inside the model, not that the model worked it out.

Everything goes to outputs/hidden/; nothing in weights/ or results/ is changed. Extraction
skips a model whose file already exists (--force to redo).

Examples:
    uv run python scripts/download_assets.py --only weights --models SmolLM2-1.7B gemma-3-1b-base Qwen2.5-7B
    uv run python scripts/hidden_states.py sample
    uv run python scripts/hidden_states.py extract                        # all six
    uv run python scripts/hidden_states.py extract --models SmolLM2-360M  # one, e.g. on a laptop
    uv run python scripts/hidden_states.py analyze
"""

from __future__ import annotations

import argparse
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lortrace.benchmark import baselines as bl  # noqa: E402
from lortrace.benchmark import representations as rep  # noqa: E402

MODELS = ["SmolLM2-360M", "SmolLM2-1.7B", "gemma-3-270m", "gemma-3-1b-base", "Qwen2.5-0.5B", "Qwen2.5-7B"]
DEPTHS = [0.25, 0.5, 0.75, 1.0]
GAP = "curtailment_gap"
OUT = ROOT / "outputs" / "hidden"
N_ALARMS = 392  # as many as the AEMO forecast raises over 2022 to July 2024
N_NORMAL = 1500


def model_config(model: str):
    from lortrace.benchmark.config import load_config

    return load_config(ROOT / "configs" / "models" / f"{model}.yaml")


def released(model: str) -> dict[str, np.ndarray]:
    with np.load(ROOT / "results" / model / "val_test_scores.npz") as z:
        return {k: z[k] for k in z.files}


def eval_windows():
    """The scored 2022 to July 2024 windows, their feature names and the config they come from."""
    from lortrace.benchmark.preprocessing import EVAL_SPLIT, load_manifest, load_split

    cfg = model_config(MODELS[0])
    return load_split(cfg, EVAL_SPLIT), load_manifest(cfg)


# --------------------------------------------------------------------------- sample


def sample(args) -> None:
    ev, _ = eval_windows()
    ranks = []
    for model in MODELS:
        z = released(model)
        if not np.array_equal(z["end_ts"], ev["end_ts"]):
            raise SystemExit(f"{model}: released scores and windows do not line up")
        ranks.append(pd.Series(z["scores"]).rank().to_numpy())
    lor = released(MODELS[0])["actual_sev"] > 0  # corrected labels, as in results/
    index, group = rep.sample_windows(lor, np.mean(ranks, axis=0), N_ALARMS, N_NORMAL, args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / "sample.npz", index=index, group=group, end_ts=ev["end_ts"][index])
    counts = pd.Series(group).value_counts()
    print(f"{len(index)} windows: " + ", ".join(f"{n} {g}" for g, n in counts.items()))
    print(f"wrote {OUT / 'sample.npz'}")


def load_sample() -> dict[str, np.ndarray]:
    path = OUT / "sample.npz"
    if not path.is_file():
        raise SystemExit("no sample yet: run `scripts/hidden_states.py sample` first")
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- extract


def decoder_layers(model):
    """The model's list of decoder layers: the longest ModuleList named ``...layers``."""
    import torch.nn as nn

    found = [m for name, m in model.named_modules() if isinstance(m, nn.ModuleList) and name.endswith("layers")]
    if not found:
        raise SystemExit("could not find the decoder layers in this model")
    return max(found, key=len)


def extract_one(model_name: str, chosen: np.ndarray, force: bool) -> None:
    import os

    path = OUT / f"{model_name}.npz"
    if path.is_file() and not force:
        print(f"{model_name}: {path.name} exists, skipped (--force to redo)")
        return
    cfg = model_config(model_name)
    adapter = ROOT / "weights" / model_name / "adapter"
    if not (adapter / "adapter_config.json").is_file():
        raise SystemExit(f"missing adapter: run scripts/download_assets.py --only weights --models {model_name}")

    # Same settings as scoring (see lortrace/benchmark/scoring.py).
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    import torch
    from tqdm import tqdm
    from unsloth import FastLanguageModel

    from lortrace.benchmark.preprocessing import EVAL_SPLIT, load_manifest, load_split
    from lortrace.benchmark.scoring import _causal_lm_logits
    from lortrace.benchmark.serialization import resolve_text_tokenizer, serializer_from_manifest

    manifest = load_manifest(cfg)
    names = manifest["per_step_features"]
    serializer = serializer_from_manifest(manifest)
    data = load_split(cfg, EVAL_SPLIT)
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(adapter),
        max_seq_length=cfg.model.max_seq_length,
        dtype=cfg.model.dtype,
        load_in_4bit=cfg.model.load_in_4bit,
    )
    FastLanguageModel.for_inference(model)
    tokenizer = resolve_text_tokenizer(tokenizer)
    device = next(model.parameters()).device
    # The first permutation scoring uses (n_permutations = 1), so the text is the scored text.
    perm = serializer.random_permutation(np.random.default_rng(cfg.seed))
    gap = names.index(GAP)

    layers = decoder_layers(model)
    expected = getattr(getattr(model, "config", None), "num_hidden_layers", None)
    if expected is not None and expected != len(layers):
        raise SystemExit(f"{model_name}: found {len(layers)} layers, the config says {expected}")
    picked = rep.depth_layers(len(layers), DEPTHS)
    state: dict = {}

    def hook(depth: int):
        def keep(_module, _inputs, output):
            h = (output[0] if isinstance(output, tuple) else output)[0].float()  # (tokens, width)
            # Pool now: later layers may update the hidden states in place.
            state["pooled"][depth] = torch.stack([h[state["value"]].mean(dim=0),
                                                  h[state["cols"] == gap].mean(dim=0)]).cpu()
        return keep

    handles = [layers[i].register_forward_hook(hook(d)) for d, i in enumerate(picked)]
    whole, gap_tokens = None, None
    try:
        for row, w in enumerate(tqdm(chosen, desc=model_name, unit="win")):
            seq = serializer.to_tokens(data["X"][w], data["Wf"][w], perm, tokenizer)
            ids = torch.tensor([seq["input_ids"]], device=device)
            state["value"] = torch.tensor(seq["value_mask"], device=device) == 1
            state["cols"] = torch.tensor(seq["col_ids"], device=device)
            state["pooled"] = {}
            with torch.no_grad():
                _causal_lm_logits(model, ids, torch.ones_like(ids))
            if len(state["pooled"]) != len(picked):
                raise SystemExit(f"{model_name}: the layer hooks did not run")
            pooled = torch.stack([state["pooled"][d] for d in range(len(picked))]).numpy()  # (depths, 2, width)
            if whole is None:
                whole = np.zeros((len(chosen), len(picked), pooled.shape[-1]), dtype=np.float32)
                gap_tokens = np.zeros_like(whole)
            whole[row] = pooled[:, 0]
            gap_tokens[row] = pooled[:, 1]
    finally:
        for h in handles:
            h.remove()
    if not (np.isfinite(whole).all() and np.isfinite(gap_tokens).all()):
        raise SystemExit(f"{model_name}: hidden states are not finite")
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(
        path, whole=whole, gap_tokens=gap_tokens, depths=np.array(DEPTHS),
        layers=np.array(picked), n_layers=np.array(len(layers)), end_ts=data["end_ts"][chosen],
    )
    print(f"{model_name}: {len(layers)} layers, kept {picked}, width {whole.shape[-1]} -> {path}")


def extract(args) -> None:
    s = load_sample()
    for model in args.models:
        extract_one(model, s["index"], args.force)


# --------------------------------------------------------------------------- analyze


def load_hidden(models: list[str], end_ts: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for model in models:
        path = OUT / f"{model}.npz"
        if not path.is_file():
            print(f"{model}: not extracted yet, left out")
            continue
        with np.load(path, allow_pickle=False) as z:
            if not np.array_equal(z["end_ts"], end_ts):
                raise SystemExit(f"{model}: extracted with another sample; run extract --force")
            out[model] = {k: z[k] for k in z.files}
    return out


def probe_scores(H: np.ndarray, lor: np.ndarray, surplus: np.ndarray, weeks: np.ndarray) -> tuple[float, float]:
    """Out-of-fold ROC-AUC for LOR and R^2 for the lowest surplus, with folds grouped by week."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.metrics import r2_score, roc_auc_score
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    H = H.astype(np.float64)
    p_lor, p_surplus = np.zeros(len(H)), np.zeros(len(H))
    for train, test in GroupKFold(n_splits=5).split(H, groups=weeks):
        k = min(64, len(train) - 1, H.shape[1])
        clf = make_pipeline(StandardScaler(), PCA(k, random_state=0), LogisticRegression(max_iter=2000))
        p_lor[test] = clf.fit(H[train], lor[train]).predict_proba(H[test])[:, 1]
        reg = make_pipeline(StandardScaler(), PCA(k, random_state=0), Ridge(alpha=1.0))
        p_surplus[test] = reg.fit(H[train], surplus[train]).predict(H[test])
    return float(roc_auc_score(lor, p_lor)), float(r2_score(surplus, p_surplus))


def analyze(args) -> None:
    from sklearn.metrics import roc_auc_score

    from lortrace.benchmark.report import BACKBONES

    s = load_sample()
    hidden = load_hidden(args.models, s["end_ts"])
    if not hidden:
        raise SystemExit("nothing extracted yet")
    ev, manifest = eval_windows()
    names = manifest["per_step_features"]
    rows = s["index"]
    lor = released(MODELS[0])["actual_sev"][rows] > 0
    surplus = -bl.lowest_surplus(ev, names)[rows]  # lowest surplus in the window, z-scored
    weeks = pd.to_datetime(s["end_ts"]).to_period("W").astype(str).to_numpy()
    label = {m: BACKBONES.get(m, (m, ""))[0] for m in hidden}

    geometry, probes = [], []
    for model, z in hidden.items():
        own = roc_auc_score(lor, released(model)["scores"][rows])
        for d, depth in enumerate(z["depths"]):
            H = z["whole"][:, d].astype(np.float64)
            geometry.append({"model": label[model], "depth": depth, "layer": int(z["layers"][d]) + 1,
                             "n_layers": int(z["n_layers"]), "width": H.shape[1],
                             "sample_share": rep.sample_share(H), "effective_rank": rep.effective_rank(H),
                             "mean_cosine": rep.mean_cosine(H)})
            auc, r2 = probe_scores(H, lor, surplus, weeks)
            probes.append({"model": label[model], "depth": depth, "probe_lor_roc_auc": auc,
                           "probe_surplus_r2": r2, "own_score_roc_auc": own})
    surplus_auc = roc_auc_score(lor, -surplus)

    similarity = []
    for a, b in combinations(hidden, 2):
        for d, depth in enumerate(hidden[a]["depths"]):
            Xa, Xb = hidden[a]["whole"][:, d], hidden[b]["whole"][:, d]
            Ga, Gb = hidden[a]["gap_tokens"][:, d], hidden[b]["gap_tokens"][:, d]
            same = a.split("-")[0].lower()[:4] == b.split("-")[0].lower()[:4]
            similarity.append({"model_a": label[a], "model_b": label[b], "same_family": same, "depth": depth,
                               "cka": rep.linear_cka(Xa, Xb), "svcca": rep.svcca(Xa, Xb),
                               "cka_gap_tokens": rep.linear_cka(Ga, Gb)})

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {"geometry": pd.DataFrame(geometry), "probes": pd.DataFrame(probes),
              "similarity": pd.DataFrame(similarity)}
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False, float_format="%.6f", lineterminator="\n")
    pd.set_option("display.width", 160)
    for name, table in tables.items():
        print(f"\n== {name} ==\n{table.to_string(index=False, float_format='%.3f')}")
    print(f"\nlowest surplus on the same windows: ROC-AUC {surplus_auc:.3f}")
    plot(tables, list(label.values()), out)
    print(f"\nwrote {out}")


def plot(tables: dict[str, pd.DataFrame], models: list[str], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sim = tables["similarity"]
    if len(models) > 1:
        depths = sorted(sim.depth.unique())
        fig, axes = plt.subplots(1, len(depths), figsize=(3.3 * len(depths), 3.4), constrained_layout=True)
        for ax, depth in zip(np.atleast_1d(axes), depths):
            m = pd.DataFrame(np.eye(len(models)), index=models, columns=models)
            for r in sim[sim.depth == depth].itertuples():
                m.loc[r.model_a, r.model_b] = m.loc[r.model_b, r.model_a] = r.cka
            im = ax.imshow(m.to_numpy(), vmin=0, vmax=1, cmap="Blues")
            for i in range(len(models)):
                for j in range(len(models)):
                    v = m.iat[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                            color="white" if v > 0.6 else "#1f2933")
            ax.set_xticks(range(len(models)), models, rotation=60, ha="right", fontsize=7)
            ax.set_yticks(range(len(models)), models if ax is np.atleast_1d(axes)[0] else [], fontsize=7)
            ax.set_title(f"{int(depth * 100)}% of the depth", fontsize=9)
        fig.colorbar(im, ax=axes, shrink=0.8, label="Linear CKA (1 = same representation)")
        fig.savefig(out / "fig_similarity.png", dpi=300)
        plt.close(fig)

    geo = tables["geometry"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), constrained_layout=True)
    for ax, col, title in zip(axes, ["sample_share", "effective_rank", "mean_cosine"],
                              ["Share that differs between hours", "Effective rank", "Mean cosine between hours"]):
        for model in models:
            g = geo[geo.model == model]
            ax.plot(g.depth * 100, g[col], marker="o", lw=1.5, ms=4, label=model)
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("Depth (%)")
        ax.set_xticks([25, 50, 75, 100])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=7, frameon=False)
    fig.savefig(out / "fig_geometry.png", dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("sample", help="Choose the windows (CPU).")
    p.add_argument("--seed", type=int, default=3407)
    p = sub.add_parser("extract", help="Collect hidden states (GPU).")
    p.add_argument("--models", nargs="+", default=MODELS, metavar="NAME")
    p.add_argument("--force", action="store_true", help="Redo models already extracted.")
    p = sub.add_parser("analyze", help="Measure and compare (CPU).")
    p.add_argument("--models", nargs="+", default=MODELS, metavar="NAME")
    p.add_argument("--out", default=str(OUT))
    args = parser.parse_args()
    {"sample": sample, "extract": extract, "analyze": analyze}[args.command](args)


if __name__ == "__main__":
    main()
