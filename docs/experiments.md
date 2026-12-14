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
trained on other hardware. Report all four runs, whatever they show.

The `no-lor` models of 14 December 2026 were trained just before the labels of 16 June 2021
were corrected (see [`lor_labels.md`](lor_labels.md)). They swap 118 of the 20,000 windows; with
the current labels it would be 115, and other random replacements.

Everything is written to `outputs/experiments/<run>/<model>/`. `results/`, `weights/` and the
Hugging Face repositories are not changed.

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

Copy `experiments.tar.gz` to your machine before deleting the instance.
