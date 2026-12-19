# Follow-up experiments

Four runs on three backbones (SmolLM2 360M, Gemma 3 270M, Qwen2.5 0.5B), to test why the
anomaly score misses many LOR hours. They do not replace the results of the 15 backbones.

| Run | What changes | Training |
|---|---|---|
| `features` | Score saved per feature; full score against the score without the curtailment gap | None |
| `control` | Nothing: the same recipe, retrained on the same GPU | Yes |
| `no-gap` | Curtailment gap removed from the text | Yes |
| `no-lor` | Training windows within an hour of an Actual LOR swapped for normal ones (semi-supervised) | Yes |

Compare `no-gap` and `no-lor` with `control`, not with the released adapters, which were
trained on other hardware. Report every run, whatever it shows.

One extra run, `longer`, is `control` for SmolLM2 360M with 1,200 training steps instead of 300.
It was scored on 2022 only.

## Results

Final tables: [`results/experiments/`](../results/experiments) (`val` = 2022, `test` = 2023 to
July 2024). Precision, recall and F1 raise as many alarms as the AEMO forecast in the same period.

| ROC-AUC / average precision | 2022 (109 LOR hours) | 2023 to July 2024 (143 LOR hours) |
|---|---|---|
| SmolLM2 360M, released | 0.640 / 0.023 | 0.739 / 0.130 |
| SmolLM2 360M, gap not counted | 0.761 / 0.051 | 0.820 / 0.188 |
| Gemma 3 270M, released | 0.626 / 0.020 | 0.732 / 0.111 |
| Gemma 3 270M, gap not counted | 0.737 / 0.038 | 0.804 / 0.140 |
| Qwen2.5 0.5B, released | 0.627 / 0.021 | 0.730 / 0.100 |
| Qwen2.5 0.5B, gap not counted | 0.746 / 0.042 | 0.805 / 0.150 |

Retraining without the gap (`no-gap`) gives similar gains over `control`. Removing LOR hours from
training (`no-lor`) changes ROC-AUC by at most 0.01, and `longer` is slightly worse than `control`.

The curtailment gap was identified as a problem using the labels of both periods, so 2023 to July
2024 is not a fully untouched test of that choice.

Figures for the score without the gap (CPU only), written to `outputs/figures/` as `fig6` to `fig8`.
`fig6` also needs `data/` and the scores in `outputs/experiments/features/`:

```bash
uv run python scripts/make_experiment_figures.py
```

`report` takes the labels from `results/`, not from the score files: the models were scored just
before one LOR on 6 July 2022 was corrected, so the files hold 112 LOR hours for 2022 instead of 109.

The `no-lor` models of 14 December 2026 were trained just before the labels of 16 June 2021
were corrected (see [`lor_labels.md`](lor_labels.md)). They swap 118 of the 20,000 windows; with
the current labels it would be 115, and other random replacements.

Everything is written to `outputs/experiments/<run>/<model>/`. The main results,
`weights/` and the Hugging Face repositories are not changed.

## Run on a rented GPU

Needs one NVIDIA GPU with CUDA 12.8 or newer; 48 GB (L40S) fits the three models side by side.
Use a PyTorch template and about 60 GB of disk.

```bash
# Setup
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
git clone https://github.com/arashlove/LORTrace.git && cd LORTrace
uv sync --extra gpu
uv run python scripts/download_assets.py --models SmolLM2-360M gemma-3-270m Qwen2.5-0.5B
uv run python scripts/experiments.py prepare

# The three models side by side: 2022 first, then 2023 to July 2024
for m in SmolLM2-360M gemma-3-270m Qwen2.5-0.5B; do
  nohup sh -c "uv run python scripts/experiments.py run --models $m --split val && \
    uv run python scripts/experiments.py run --models $m --split test" > exp_$m.log 2>&1 &
done

# Progress
grep "===\|Done\|Error" exp_*.log
```

If a run stops, start the same loop again. Finished steps are skipped and scoring resumes.

```bash
# When every log ends with "Done"
uv run python scripts/experiments.py report
uv run python scripts/experiments.py report --split test
tar czf experiments.tar.gz --exclude='trainer' --exclude='processed' outputs/experiments exp_*.log
```

Copy `experiments.tar.gz` to your machine before deleting the instance, and unpack it in the
repository folder. Then write the final tables:

```bash
uv run python scripts/experiments.py report --out results/experiments
uv run python scripts/experiments.py report --split test --out results/experiments
```
