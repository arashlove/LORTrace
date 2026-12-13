# Reference results

Reference outputs (scores and metrics), one folder per backbone. Scores were computed
on an NVIDIA L40S with the released adapters; windows are tokenized exactly as in
training (`serialization_version` 3).

| File | Content |
|---|---|
| `val_test_scores.npz` | Value-token NLL anomaly score for each of the 22,602 pooled validation+test windows, plus `end_ts`, `actual_sev`, `forecast_sev`, `has_label`, `rrp_last`, `serialization_version`. |
| `metrics_actual_lor.json` | All metrics with Actual LOR as ground truth (ROC-AUC, AP, recall/precision/F1 at q90/q95/q99, per-severity recall, Forecast LOR baseline). |
| `metrics_forecast_lor.json` | Same metrics with Forecast LOR as ground truth. |

Recompute the metrics from these scores, check they match, and build the figures and
tables in `outputs/figures/` (CPU only):

```bash
uv run python scripts/reproduce.py --mode evaluate
```
