# Hidden states of six backbones

The 15 backbones rank the hours almost the same way: the Spearman correlation between
any two models' scores is 0.983 to 0.998. `scripts/hidden_states.py` asks whether they
also represent the hours alike inside, or only score them alike.

## Models

Two sizes from each of three families:

| Family | Small | Large |
|---|---|---|
| SmolLM2 | 360M | 1.7B |
| Gemma 3 | 270M | 1B (base) |
| Qwen2.5 | 0.5B | 7B |

The small model of each family is the one used in [`experiments.md`](experiments.md).

## Windows

The same windows for every model, all from 2022 to July 2024:

- every Actual LOR hour (252);
- false alarms: of the 392 hours the six models agree are most suspicious (mean rank of
  their scores), those that are not LOR; 392 is the number of AEMO forecast alarms;
- 1,500 other hours at random (seed 3407).

## What is kept

Each window is read with the released adapter, as the scoring reads it: the same text,
tokens and feature order. Nothing is trained or scored. The hidden state after the decoder
layer at 25, 50, 75 and 100% of the depth is averaged:

- over the window's value tokens: one vector per window and depth;
- over the curtailment gap's tokens only.

## Measures

For each model and depth (`geometry.csv`):

- **sample share**: the share of the energy that differs between windows; the rest is
  shared by every window. This is f in SADL (Sun et al., 2026).
- **effective rank**: how many directions the differences use.
- **mean cosine**: how alike two windows look, from 0 to 1.

For each pair of models and depth (`similarity.csv`):

- **linear CKA** and **SVCCA** (top 50 directions): 1 when the two models hold the same
  representation of the windows up to a rotation and scale. Both are computed for the
  whole window and, for CKA, for the gap tokens.

For each model and depth (`probes.csv`), a linear probe (64 principal directions, then
logistic or ridge regression):

- finds LOR hours (ROC-AUC), next to the model's own score on the same windows;
- predicts the lowest surplus of the window (R²).

The probes are tested on weeks they were not fitted on (5 folds, grouped by week).
Surplus is in the input text, so a probe that finds it shows that the information is
still there inside the model, not that the model worked it out. The sample over-represents
LOR hours, so its ROC-AUC values are comparable with each other, not with the main results.

## Running

```
uv run python scripts/download_assets.py --only weights --models SmolLM2-1.7B gemma-3-1b-base Qwen2.5-0.5B gemma-3-270m Qwen2.5-7B
uv run python scripts/hidden_states.py sample      # CPU, seconds
uv run python scripts/hidden_states.py extract     # GPU, all six; --models to pick
uv run python scripts/hidden_states.py analyze     # CPU
```

Everything goes to `outputs/hidden/`: one file per model, the three tables,
`fig_similarity.png` and `fig_geometry.png`. A model whose file exists is skipped; use
`--force` to redo it. `analyze` uses whichever models have been extracted.
