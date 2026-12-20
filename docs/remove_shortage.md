# Removing the shortage directions

A linear probe finds LOR hours in the hidden states much better than the model's own score
([`hidden_states.md`](hidden_states.md)). That shows the information is there, not whether
the score uses it. `scripts/remove_shortage.py` removes the information while the model
reads a window, and scores the window again.

## What is removed

The windows are those of the hidden-state sample. Whole weeks are split into two halves
with the same number of LOR hours. On one half, a probe for LOR and a probe for the lowest
surplus are fitted on the hidden states, the two directions they use are removed, and this
is repeated for 8 rounds (INLP, Ravfogel et al., 2020): 16 directions. They are then removed
from every token in the windows of the other half, so no window is scored with directions
fitted on it. The part of the hidden state along these directions is set to its mean.

The removal is made after the decoder layer at 25, 50, 75 or 100% of the depth, or after
all four.

## Controls

Two controls remove 16 directions found in the same way after shuffling the targets between
windows. The effect of interest is the shortage removal minus the controls, with a 95%
interval from drawing whole weeks again.

## Reading the report

`summary.csv`, one row per condition:

- `score_lor_roc_auc`, `rank_corr_with_intact`: the score after the removal.
- `variance_removed`: share of the differences between windows that was removed. Check that
  it is similar for the shortage directions and the controls.
- `probe_before`, `probe_after`: what a new probe finds where the removal was made.
- `last_layer_probe`: what a new probe finds in the last layer. If it is high again, later
  layers recovered the information and the removal was not complete.

The report also prints a probe that sees only the hour and month. LOR hours fall at certain
times, so a probe can stay above 0.5 without any information on supply.

`features.csv` has the mean change of each feature's part of the score.

If the score hardly changes compared with the controls, it does not depend on the removed
directions. The test covers linear information at the chosen layers only.

## Running

```
uv run python scripts/hidden_states.py sample
uv run python scripts/hidden_states.py extract --models SmolLM2-360M
uv run python scripts/remove_shortage.py run --models SmolLM2-360M --limit 20   # quick check
uv run python scripts/remove_shortage.py run --models SmolLM2-360M
uv run python scripts/remove_shortage.py report --models SmolLM2-360M
```

SmolLM2 360M takes a little over an hour on a 6 GB laptop GPU. Runs resume. Everything goes
to `outputs/removal/<model>/`.
