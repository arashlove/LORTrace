# LORTrace

Language models for electricity-market stress: detecting and explaining
**Lack-of-Reserve (LOR)** conditions in the Australian National Electricity
Market (NEM) from AEMO five-minute dispatch data and Sydney temperature.

> Arash Karimadini, Kaveh Karimadini, Xuyun Zhang, Usman Naseem, Amin Beheshti
> School of Computing, Macquarie University

| Asset | Where |
|---|---|
| Code, configs, reference scores and metrics | this repository |
| Raw data and LOR labels (~55 MB) | this repository, [`data/`](data/README.md) |
| LoRA adapters for all 15 backbones (~1.6 GB) | [`arashlove/lortrace-adapters`](https://huggingface.co/arashlove/lortrace-adapters) (Hugging Face) |

## Quick start

Rebuild every metric, figure and table in the paper from a fresh clone. No GPU and no
downloads beyond the Python packages; it takes a few minutes.

```bash
git clone https://github.com/arashlove/LORTrace.git
cd LORTrace
uv sync
uv run python scripts/reproduce.py
```

The figures and tables are written to `outputs/figures/`. This uses the released scores in
`results/`, so it needs no data or adapters. To preprocess the data or rebuild the labels,
download the [dataset](https://huggingface.co/datasets/arashlove/aemo-nem-lor) (58 MB) first:

```bash
uv run python scripts/download_assets.py --only data
```

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10 (uv installs it if needed).

```bash
uv sync                 # CPU-only: preprocessing, evaluation, figures, tests
uv sync --extra gpu     # + PyTorch (CUDA 12.8), Unsloth, Transformers, TRL, PEFT
```

The GPU extra is locked for Linux and Windows x86-64 with an NVIDIA GPU
(tested on an RTX 3050 6 GB and Colab T4/L4/A100). Exact versions are pinned
in [`uv.lock`](uv.lock).

---

## Overview

| Pipeline | Code | Status |
|---|---|---|
| Unsupervised LLM anomaly detection | [`lortrace.benchmark`](src/lortrace/benchmark/) | Implemented: [reproduce](#reproducing-the-results) |
| Mechanistic interpretability of the fine-tuned detectors | `lortrace.interp` | Planned extension |

We adapt the AnoLLM serialize → fine-tune → likelihood recipe
([Tsai et al., ICLR 2025](https://github.com/amazon-science/AnoLLM-large-language-models-for-tabular-anomaly-detection)) from
independent tabular rows to ordered five-minute market windows from the
NEM's NSW1 region. Fifteen pretrained backbones (135M–8B parameters) are
LoRA-fine-tuned without supervision and score each one-hour window by
value-token negative log-likelihood. Scores are evaluated against reconstructed
**Actual LOR** events, with AEMO **Forecast LOR** notices as an institutional
baseline.

### Main results

Pooled validation + test set: 22,602 one-hour windows, 252 Actual LOR (1.11%: 202 LOR1,
50 LOR2). Recall is at model-specific score quantiles; the best value in each column is
bold. Backbones are grouped by family, smallest first. All scores were computed on an
NVIDIA L40S (see [Reproducibility](#reproducibility-what-to-expect)).

| Backbone | ROC-AUC | AP | Recall q90 | Recall q95 | Recall q99 |
|---|---|---|---|---|---|
| SmolLM2 135M | 0.691 | 0.079 | 0.286 | 0.234 | **0.159** |
| SmolLM2 360M | **0.697** | **0.080** | **0.290** | **0.238** | 0.155 |
| SmolLM 1.7B | 0.690 | 0.064 | 0.270 | 0.206 | 0.091 |
| SmolLM2 1.7B | 0.681 | 0.064 | 0.270 | 0.218 | 0.131 |
| Gemma 3 270M | 0.687 | 0.068 | 0.266 | 0.218 | 0.127 |
| Gemma 3 1B (base) | 0.687 | 0.063 | 0.282 | 0.230 | 0.127 |
| Gemma 2 2B IT | 0.674 | 0.055 | 0.258 | 0.206 | 0.115 |
| Gemma 2 2B (base) | 0.669 | 0.053 | 0.258 | 0.210 | 0.115 |
| Qwen2.5 0.5B | 0.686 | 0.061 | 0.266 | 0.214 | 0.119 |
| Qwen2.5 1.5B | 0.682 | 0.057 | 0.270 | 0.206 | 0.119 |
| Qwen2.5 7B | 0.672 | 0.049 | 0.262 | 0.198 | 0.099 |
| Qwen2.5-VL 7B Instruct | 0.670 | 0.055 | 0.250 | 0.198 | 0.111 |
| Mistral 7B v0.3 | 0.674 | 0.050 | 0.262 | 0.206 | 0.107 |
| Cosmos Reason1 7B | 0.673 | 0.054 | 0.254 | 0.206 | 0.119 |
| Llama 3.1 8B | 0.670 | 0.050 | 0.266 | 0.206 | 0.103 |

For reference, AEMO's own forecast (published at least 60 minutes ahead) covers 161 of
the 252 Actual LOR windows: recall 0.639, precision 0.411, from 392 flagged windows. It is
a different task: AEMO predicts ahead using its reserve projections, while the models score
how unusual the recorded hour is and never see LOR labels.

Two simple baselines on the same windows. Precision, recall and F1 flag the 392 highest
scores, the same number as the AEMO forecast:

| Method | ROC-AUC | AP | Precision | Recall | F1 |
|---|---|---|---|---|---|
| AEMO forecast | – | – | 0.411 | 0.639 | 0.500 |
| Lowest surplus (availability − demand) | 0.970 | 0.339 | 0.311 | 0.484 | 0.379 |
| Isolation Forest (mean of 10 seeds) | 0.862 | 0.067 | 0.048 | 0.075 | 0.059 |
| SmolLM2 360M | 0.697 | 0.080 | 0.120 | 0.187 | 0.146 |

`uv run python scripts/baselines.py` writes all backbones, also split into 2022 and 2023–24,
to [`results/baselines.csv`](results/baselines.csv). Follow-up experiments on three backbones
are described in [`docs/experiments.md`](docs/experiments.md), with their tables in
[`results/experiments/`](results/experiments). [`docs/hidden_states.md`](docs/hidden_states.md)
compares the hidden states of six backbones, and [`docs/jev.md`](docs/jev.md) asks
instruct models directly whether an hour is a Lack of Reserve.
[`docs/remove_shortage.md`](docs/remove_shortage.md) tests whether the score uses the shortage
information in the hidden states. [`docs/learn_lor.md`](docs/learn_lor.md) trains on the LOR
labels and warns of an LOR hours ahead.

[`docs/lor_labels.md`](docs/lor_labels.md) gives the AEMO documents behind the LOR labels
and how the labels were checked.

### Reproducing the results

Everything runs through [`scripts/reproduce.py`](scripts/reproduce.py), at
three levels of cost. Each run saves the exact config it used to
`outputs/<mode>/<model>/config.yaml`.

#### Level 1: Metrics and figures from the released scores (CPU, minutes)

```bash
uv run python scripts/reproduce.py --mode evaluate
```

Recomputes every metric from `results/<model>/val_test_scores.npz`, checks that it
matches the released metrics in `results/`, and builds the figures (PNG + PDF) and tables
(CSV) in `outputs/figures/`:

| Output | Content |
|---|---|
| `fig1_roc_auc` | ROC-AUC per backbone |
| `fig2_recall_quantiles` | Recall at q90 / q95 / q99 vs Forecast LOR |
| `fig3_precision_recall_q90` | Precision vs recall at q90 |
| `fig4_severity_q90` | LOR1 / LOR2 recall at q90 vs Forecast LOR |
| `fig5_score_distributions` | Score distributions with quantile thresholds |
| `table_ranking`, `table_precision_f1`, `table_severity`, `table_training` | The numbers behind the figures |

An optional HTML report with the same figures is in
[`report/results.qmd`](report/results.qmd) (needs [Quarto](https://quarto.org) and
`uv sync --group report`; then `uv run quarto render report/results.qmd`).

#### Level 2: Rescore with the released adapters (GPU, hours)

```bash
uv sync --extra gpu
uv run python scripts/download_assets.py            # data + adapters from the Hugging Face Hub
uv run python scripts/reproduce.py --mode rescore   # all 15 backbones, smallest first
uv run python scripts/reproduce.py --mode rescore --models gemma-3-270m   # or a subset
```

The base checkpoints (`unsloth/*`) are downloaded from the Hub on first use.
Scoring checkpoints every 512 windows; re-running resumes an interrupted run
(`--force` restarts). Compare your scores with the released ones:

```bash
uv run python scripts/compare_results.py            # results/ vs outputs/rescore/
```

#### Reproducibility: what to expect

**Reference hardware.** Our reproduction runs use a RunPod **NVIDIA L40S (48 GB)**
on Linux (CUDA 12.8, PyTorch 2.8.0+cu128, Unsloth 2026.11.4, Transformers 4.56.2,
bitsandbytes 0.50.2, all pinned in [`uv.lock`](uv.lock)). This is the recommended
setup for replication.

**Fixed:** the data and labels, splits, windowing (12 × 5 min, stride 12),
serialization, the within-step feature permutation (seeded with `seed: 3407`), the
LoRA adapters and the software versions. The adapters for Gemma 3 1B, SmolLM2 1.7B,
Gemma 2 2B (IT and base), Qwen2.5 7B, Qwen2.5-VL 7B and Llama 3.1 8B were trained on
the reference L40S. Window ordering and labels are identical
on every machine.

**Not bit-identical:** scores depend on floating-point GPU kernels (4-bit
dequantization, bf16 matmuls, attention), so different GPU models and drivers give
slightly different numbers. To reproduce the released reference scores as closely as
possible, use the reference hardware and the locked environment above.

**Use Linux with an NVIDIA GPU (Ampere or newer, bf16).** `dtype: null` selects
bf16 on Ampere+ and fp16 on older GPUs (e.g. T4), which can shift scores further.

#### Level 3: Retrain from scratch (GPU, longest)

```bash
uv run python scripts/download_assets.py --only data
uv run python scripts/reproduce.py --mode retrain --models SmolLM2-135M
```

Fine-tunes the backbone on the 2015–2021 training windows (20,000 windows,
300 steps, seed 3407), then scores and evaluates. 7B models need ~16 GB+ of
GPU memory.

#### Rebuilding the labels (CPU, minutes)

```bash
uv run python scripts/download_assets.py --only data
uv run python scripts/build_labels.py --check
```

Rebuilds the Actual and Forecast LOR labels from the raw AEMO market notices and compares
them with `data/labels/`. See [`data/README.md`](data/README.md) for how the labels are
defined and [`docs/lor_labels.md`](docs/lor_labels.md) for the AEMO sources and checks.

#### Individual stages

```bash
uv run python scripts/preprocess.py --config configs/models/gemma-3-270m.yaml
uv run python scripts/train.py      --config configs/models/gemma-3-270m.yaml
uv run python scripts/score.py      --config configs/models/gemma-3-270m.yaml --split all
uv run python scripts/evaluate.py   --config configs/models/gemma-3-270m.yaml
uv run python scripts/run_pipeline.py --smoke-test   # CPU-only plumbing check
```

#### Running on RunPod (optional)

Levels 2 and 3 need an NVIDIA GPU. If you don't have one locally, a
[RunPod](https://www.runpod.io/) pod works with the same commands. The quick
version is below; see [`docs/runpod.md`](docs/runpod.md) for the full
step-by-step guide (pod choice, checks, tmux, progress monitoring, copying
results off).

**Pod setup.** Pick any PyTorch template with **CUDA 12.8+** (NVIDIA driver
≥ 570), since the locked PyTorch uses cu128 wheels. We use an **L40S (48 GB)**,
the reference hardware and the cheapest option we found for the full run. Any
24 GB+ GPU (e.g. RTX 4090, L4, A5000, A40) also runs all fifteen backbones; the 7B/8B
models need ~16 GB+. Attach a network
volume (~80 GB) mounted at `/workspace` so the environment, data and base
checkpoints survive pod restarts.

```bash
cd /workspace

# Keep caches on the persistent volume (the container disk is small)
export UV_CACHE_DIR=/workspace/.cache/uv
export HF_HOME=/workspace/.cache/huggingface

# Install uv and clone
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
git clone https://github.com/arashlove/LORTrace.git && cd LORTrace

# Environment (Python 3.10 + pinned GPU stack in .venv; the template's own torch is not used)
uv sync --extra gpu

# Data and adapters from the Hugging Face Hub
uv run python scripts/download_assets.py

# Quick check on one small model, then the full run
uv run python scripts/reproduce.py --mode rescore --models gemma-3-270m
uv run python scripts/reproduce.py --mode rescore
```

`--mode rescore` runs preprocess → score → evaluate for each backbone; per-model
metrics land in `outputs/rescore/<model>/evaluation/`. If the pod is
interrupted, re-run the same command and scoring resumes from its last checkpoint.
Run long jobs inside `tmux` (or with `nohup`) so they survive a dropped SSH or
web-terminal session.

The summary figures are built at the end, in `outputs/figures_rescore/`.

### Method summary

- **Data.** NSW1 5-minute dispatch series 2015–2024 (deduplicated, last record
  per timestamp). Per-step features: RRP, demand, temperature, available
  generation, net interchange, intermittent generation, availability surplus
  (`AVAILABLEGENERATION − TOTALDEMAND`) and UIGF-to-cleared gap; window-level
  hour, weekday, month and battery activity.
- **Splits.** Chronological: train 2015–2021, validation 2022, test
  2023-01-01 → 2024-07-30, with a 12-step embargo at every boundary. Scaling
  statistics are fitted on train only.
- **Windows.** 12 steps (one hour), stride 12, serialized as
  `name is value` with values z-scored to one decimal.
- **Labels.** Actual and Forecast LOR periods as stated in the text of AEMO's market
  notices, following every update and cancellation. The forecast baseline uses only
  notices published at least 60 minutes before each interval.
- **Training.** Fully unsupervised LoRA (r = α = 16) on 20,000 training
  windows, 300 steps, effective batch 8; LOR labels never enter the inputs or
  the sample selection.
- **Scoring.** Sum of NLL over value tokens only (K = 1 permutation).
- **Evaluation.** ROC-AUC, AP, recall/precision/F1 at score quantiles
  q ∈ {0.90, 0.95, 0.99} of the pooled validation + test set, and per-severity
  recall (LOR1, LOR2; no Actual LOR3 occurs in the evaluation period).

---

## Planned extension: mechanistic interpretability

Once the detection results above are replicated, the project will be extended
with a mechanistic interpretability analysis of *how* the fine-tuned adapters
represent market stress. It will live in `lortrace.interp`, reuse the same data
and adapters, and add its own configs, scripts and results to this repository.

---

## Repository layout

```
├── data/                      # filled by download_assets.py (not in git, except README.md)
│   ├── raw/                   # NSW1 5-minute series and the published AEMO market notices
│   └── labels/                # LOR labels built from the notices by scripts/build_labels.py
├── configs/
│   ├── base.yaml              # shared experimental settings
│   ├── models/<model>.yaml    # one per backbone (differs only in model + paths)
│   └── assets.yaml            # Hugging Face repo ids and revisions
├── src/lortrace/
│   ├── labels.py              # market notices -> LOR labels
│   └── benchmark/             # detection pipeline: preprocessing, serialization, training, scoring, evaluation
├── scripts/                   # reproduce.py, baselines.py, experiments.py, build_labels.py, make_figures.py, download_assets.py and the stage CLIs
├── results/<model>/           # released reference scores + metrics
├── report/results.qmd         # optional HTML report (same figures as scripts/make_figures.py)
├── docs/                      # LOR label sources and checks; follow-up experiments; RunPod guide
├── notebooks/                 # how the raw files were collected from AEMO (not needed to reproduce)
├── weights/                   # weights/<model>/adapter/ is filled by download_assets.py
├── outputs/                   # everything the scripts generate (not in git)
└── tests/                     # CPU unit tests: uv run pytest
```

## Tests

```bash
uv run pytest
```

## Citation

If you use this code, data or adapters, please cite the dataset (see also
[`CITATION.cff`](CITATION.cff)):

```bibtex
@misc{karimadini2026aemonemlor,
  title     = {{AEMO NEM Lack-of-Reserve Dataset}},
  author    = {Karimadini, Arash and Karimadini, Kaveh},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/arashlove/aemo-nem-lor}
}
```

## License

- **Code:** MIT (see [`LICENSE`](LICENSE)).
- **Data:** the curated dataset (reconstructed LOR labels, cleaned and aligned
  series) is released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  Any use of the data requires citing the dataset above and acknowledging AEMO as
  the source of the underlying market data, which remains © AEMO under AEMO's
  [copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions).
  Temperature is [weather data by Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0).
  See the [dataset card](data/README.md).
- **Adapters:** each follows its base model's license (Apache-2.0, Gemma Terms
  of Use, NVIDIA Open Model License, or Llama 3.1 Community License); see [`weights/README.md`](weights/README.md).
  Please cite the dataset if you use them.
