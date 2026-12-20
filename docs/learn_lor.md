# Learning from the LOR labels, and early warning

The released models never see an LOR label. The `no-lor` experiment
([`experiments.md`](experiments.md)) only took LOR hours *out* of the training data. Here the
labels of 2015–2021 are shown to the models.

## Judging the hour: `scripts/learn_lor.py`

| Command | What learns from the labels | Needs |
|---|---|---|
| `simple` | Logistic regression, extra trees and boosting on the hour's numbers; no language model | CPU |
| `extract`, then `probe` | Logistic regression on the hidden states of a released model, alone and with the numbers | GPU, then CPU |
| `finetune` | The LoRA adapter itself, with a small output head | GPU |
| `report` | Compares everything | CPU |

- **Same training hours for all:** the 214 LOR hours of 2015–2021 and 8,000 other hours at random.
- **Nothing is chosen on 2022.** Depth and penalty are fitted on 2015–2020 and compared on 2021,
  then the winner is fitted on 2015–2021. Fine-tuning uses fixed settings: 300 steps of 8 hours,
  2 of them LOR, with a new feature order each time, as in the released training.
- **The question:** does the language model add anything? Compare `hidden states` with `numbers
  logistic`. If it is not better, the numbers alone were enough.

These methods see the hour they judge. The AEMO forecast is made at least an hour ahead.

```bash
uv run python scripts/learn_lor.py simple
uv run python scripts/learn_lor.py extract  --models SmolLM2-360M Qwen2.5-7B --batch 16
uv run python scripts/learn_lor.py probe    --models SmolLM2-360M Qwen2.5-7B
uv run python scripts/learn_lor.py finetune --models SmolLM2-360M Qwen2.5-7B --micro 8
uv run python scripts/learn_lor.py report
```

`extract` and `finetune` can be started again: hours already read and adapters already trained are
kept.

## Two checks on the hidden-state result

The hidden states find far more LOR hours than the likelihood score, but that comparison has two
gaps. Both checks use the same training hours, classifier and choice on 2021 as `probe`.

**1. The hidden states were shown the labels, the likelihood score was not.** `likelihood` trains
the classifier on the model's own score, in three forms: the score of each feature, the score of
each feature at each 5-minute step, and the latter with hour, weekday and month. If these stay well
below the hidden states, the score loses information that the model has. If they catch up, the
labels made the difference, not the hidden states.

**2. The hidden states may only pass on the input numbers.** `--weights random` builds the same
architecture with weights that were never trained; `--weights base` is the model before our
fine-tuning. If `random` does as well, the result does not come from what the model learned.

`report` ends with a table of the hidden states against each of these, with 95% intervals.

```bash
uv run python scripts/learn_lor.py likelihood --models SmolLM2-360M --batch 16
for w in random base; do
  uv run python scripts/learn_lor.py extract --models SmolLM2-360M --weights $w --batch 16
  uv run python scripts/learn_lor.py probe --models SmolLM2-360M --weights $w
done
uv run python scripts/learn_lor.py report
```

`--init-seed` gives other random weights.

## Warning before the hour: `scripts/jepa.py`

These models see only hours that are over, so this is a real forecast. From the last 48 hours they
give the chance of an LOR within the next 1, 2, ... 24 hours.

| Method | What it is |
|---|---|
| JEPA | Learns to predict its own summary of the coming hours, without labels. Then it is frozen, and a small predictor and head learn from the labels |
| Same network, no pretraining | The same parts trained on the labels from the start: shows what the pretraining adds |
| Logistic on recent hours | No network |
| Surplus now | The lowest surplus of the last hour; nothing is learned |

The JEPA follows HEPA ([arXiv 2605.11130](https://arxiv.org/abs/2605.11130)): causal encoder of 2
layers and width 256, shared target encoder, random horizon, L1 loss with SIGReg (weight 0.1), and an
event head that gives a rising probability. Written from the paper, not from its code. Differences:

- One token is one hour (12 steps of 8 features), not 16 steps of each series.
- No normalisation within each 48-hour context. It would remove how low the surplus is.
- Pretraining runs for a fixed 20 epochs, with batches of 256 and horizons up to 24 hours.
- The penalty on collapsed states follows the description of LeJEPA; widths and the horizon input are
  our choice.

```bash
uv run python scripts/jepa.py run
uv run python scripts/jepa.py report
```

The first table judges the next hour with as many alarms as the AEMO forecast. The second gives
average precision for an LOR within 1, 3, 6, 12 and 24 hours; guessing gives the share of such hours.

## Final check

Look at 2022 until all choices are made. Then run the same commands once with `--split test` (2023 to
July 2024).
