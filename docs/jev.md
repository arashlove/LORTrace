# JEV: asking the model directly

The LORTrace score asks a fine-tuned model how surprising an hour's numbers are.
`scripts/jev.py` asks instruct models the question itself, "is this hour a Lack of
Reserve?", and reads the answer's probability. No training and no labels are used.

## Method

The training-free recipe of LLM-as-Jev:

- Y. Li and J. Wagle. *LLM-as-Jev: LLMs Are Already Jev-Style Decision Models — When and
  How to Fine-Tune Them.* arXiv:2610.02076, 2026.
- The original Jev has no paper: D. Almeida, *Introducing System One Models & Jev*,
  TypeSafe AI blog, 2026. Its weights are not public.

The user message gives a one-line definition of LOR, the hour, and two numbered options.
The assistant turn is prefilled with `Best answer: [`, and option k is scored by the
log-probability of `k]`. A softmax over the two options gives P(LOR), the score.

Both orders of the options are asked and averaged, so the position of an option cannot
decide the answer. The report gives the mean probability of the first-shown option: far
from 0.5 means the model leans on position.

Run `uv run python scripts/jev.py show --index 0` to print what a model sees.

## How this differs from LORTrace

| | LORTrace | JEV |
|---|---|---|
| Models | 15 base models with LoRA adapters | Instruct models, no adapter |
| Values | z-scores, one decimal | Real units: MW, $/MWh, degrees C |
| Training | 300 steps on 2015–2021 | None |
| Score | Surprise at the values | P(answer "Lack of reserve") |

Both see the same eight features at 5-minute steps, the hour, weekday, month and battery
flag. Neither sees the date, so a model cannot recall events such as June 2022.

Real units are used because z-scores mean nothing to a model that was not fine-tuned on
them. The input is therefore not identical to LORTrace's; say so when comparing.

## Without the curtailment gap

`--without curtailment_gap` leaves the gap's line out of the prompt; the other seven features
are unchanged. The scores go to a separate file, and `report` lists both versions and the rank
correlation between them. JEV gives one answer for the whole hour, so the gap cannot be left
out of the score afterwards as in [`experiments.md`](experiments.md).

## Models

| Name | Checkpoint |
|---|---|
| Qwen2.5-0.5B-Instruct | `unsloth/Qwen2.5-0.5B-Instruct-bnb-4bit` |
| Qwen2.5-7B-Instruct | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` |

Their base models are in the 15 backbones, so the two approaches can be compared on the
same families. LLM-as-Jev reports that a 0.6B model is weak at this; expect the 0.5B
model to do worse than the 7B one.

## Running

```
uv run python scripts/jev.py run --models Qwen2.5-0.5B-Instruct --limit 200   # quick check
uv run python scripts/jev.py run            # both models, 2022
uv run python scripts/jev.py run --models Qwen2.5-7B-Instruct --without curtailment_gap
uv run python scripts/jev.py report         # look at 2022 only
uv run python scripts/jev.py run --split test      # once, at the end
uv run python scripts/jev.py report --split test
```

Each hour takes two forward passes per model (one per order). Runs resume. Everything goes
to `outputs/jev/`: the scores per model and `summary_<split>.csv`, which has the same metrics
as `results/baselines.csv` (alarms set to the AEMO forecast's count) plus LOR1 and LOR2 hits.
The report prints AEMO, lowest surplus, Isolation Forest and SmolLM2 360M for the same period.

As in [`experiments.md`](experiments.md), the prompt is a choice: look only at 2022 while
changing it, and score 2023 to July 2024 once.
