---
license: cc-by-4.0
pretty_name: AEMO NSW1 market windows and Lack-of-Reserve labels (2015–2026)
tags:
  - time-series
  - anomaly-detection
  - electricity-market
  - aemo
size_categories:
  - 1M<n<10M
---

# AEMO NSW1 market series and Lack-of-Reserve labels

Data from the LORTrace project (Karimadini et al.). Code:
[github.com/arashlove/LORTrace](https://github.com/arashlove/LORTrace).

> **If you use this dataset, you must cite it** (see
> [License and attribution](#license-and-attribution)).

## Files

| File | Rows | Description |
|---|---|---|
| `raw/causality_framework_2015-2026_NSW1.csv.xz` | 1,222,676 | NSW1 5-minute series: AEMO market data plus Sydney temperature from Open-Meteo, 2015-01-01 00:05 → 2026-02-02 09:00 (interval-ending timestamps). Contains duplicated timestamps from price re-runs; the pipeline keeps the last record per timestamp (1,166,508 unique). |
| `raw/market_notices/*.zip` | 115 files | AEMO `MARKETNOTICEDATA` archives exactly as published, one per month, January 2015 → July 2024. |
| `raw/market_notices_2024.csv.gz` | | The same notices for January → September 2024 in plain text, from the AEMO website. |
| `labels/Actual_LOR_Final.csv.xz` | 5,038,560 | Actual Lack-of-Reserve flags (`ACTUAL_LOR1..3`) on the 5-minute grid for all NEM regions. **Ground truth.** |
| `labels/FORECAST_LOR_Final.csv.xz` | 5,038,560 | Forecast LOR flags (`FORECAST_LOR1..3`) on the same grid, from forecasts published at least 60 minutes ahead. **Institutional baseline.** |
| `labels/actual_intervals.csv` | 471 | Start, end, level, region and notice ids of every actual LOR. |
| `labels/forecast_periods.csv` | 6,537 | Every version of every forecast period, with when it was issued and superseded. |
| `labels/needs_review.csv` | 124 | Notices worth checking by hand, e.g. not matched, not parsed or never cancelled, with the reason. |

Labels end on 2024-07-30. `pandas.read_csv` reads the `.xz` and `.gz` files directly.

## How the labels are built

`scripts/build_labels.py` rebuilds everything in `labels/` from the notices
(`--check` compares with the released files). The code is in `src/lortrace/labels.py`.

- **Stated periods, not publication times.** The body of each notice is Base64 text that
  says which period it is about, e.g. "From 1700 hrs to 1800 hrs". The labels use that
  period.
- **Interval-ending timestamps**, as in the dispatch series: a flag at `t` means
  `start < t <= end`.
- **Updates and cancellations** are followed by notice number, or by region and level when
  no usable number is given. An actual LOR that was never cancelled ends at the time its
  notice said it was expected to last until.
- **Forecast flags** at `t` use the latest version published at least 60 minutes before `t`.
- **Mistakes in AEMO's notices.** Six notices with clear typing errors are corrected and
  one forecast that AEMO called invalid is dropped. Each is listed in `labels.py`
  (`NOTICE_FIXES`, `INVALID`).

The AEMO documents behind these rules, the checks against AEMO's own reports and the known
limits are in [`docs/lor_labels.md`](https://github.com/arashlove/LORTrace/blob/main/docs/lor_labels.md).
NSW1 from 2022 was checked most closely; other regions and earlier years less so.

> Earlier versions of these labels used the publication times of the notices. If a copy
> has `.csv.gz` label files, it is the earlier version; use the files described here.

## Main series columns

`date, REGIONID, RRP, ROP, R_INTERVENTION, DISPATCHABLEGENERATION, TOTALDEMAND,
NETINTERCHANGE, DISPATCHABLELOAD, AVAILABLEGENERATION, DEMANDFORECAST,
INTERVENTION, TOTALINTERMITTENTGENERATION, UIGF, SEMISCHEDULE_CLEAREDMW,
DEMAND_AND_NONSCHEDGEN, BDU_CLEAREDMW_GEN, BDU_CLEAREDMW_LOAD, TEMPERATURE`

`TEMPERATURE` is not AEMO data. It is the hourly 2 m air temperature (°C) for Sydney from
the [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api),
converted to NEM time (UTC+10), with each hourly value repeated across its 5-minute steps.

## License and attribution

The curation of this dataset (the reconstructed Actual and Forecast LOR
labels, the cleaning, alignment and assembly of the series) is © 2026
Arash Karimadini and Kaveh Karimadini, and is released under the
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
license.

You are free to use, share and adapt the data for any purpose, **provided you
give appropriate credit**. For this dataset, appropriate credit means:

1. **Citing this dataset** (below) in any publication, report, thesis, model card or
   software that uses the data or anything derived from it, and
2. **Acknowledging AEMO** as the source of the underlying market data, and
3. **Acknowledging Open-Meteo** as the source of the temperature data.

Suggested acknowledgement: *"This work uses the AEMO NEM Lack-of-Reserve
dataset of Karimadini et al. (2026), derived from public data published by the
Australian Energy Market Operator (AEMO), with weather data by Open-Meteo.com."*

```bibtex
@misc{karimadini2026aemonemlor,
  title     = {{AEMO NEM Lack-of-Reserve Dataset}},
  author    = {Karimadini, Arash and Karimadini, Kaveh},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/datasets/arashlove/aemo-nem-lor}
}
```

### Underlying AEMO data

The source data was published by the Australian Energy Market Operator (AEMO)
via NEMWEB. © AEMO. It is used and redistributed under AEMO's
[copyright permissions](https://www.aemo.com.au/privacy-and-legal-notices/copyright-permissions),
which require accurate attribution to AEMO as the author of the source
material, and those terms continue to apply to the AEMO material. The CC BY 4.0
license above covers the authors' contributions only. AEMO does not endorse
this derived dataset.

### Temperature data

[Weather data by Open-Meteo.com](https://open-meteo.com/), licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
(DOI [10.5281/zenodo.7970649](https://doi.org/10.5281/zenodo.7970649)). Changes made:
converted to UTC+10 and repeated to 5-minute steps.
