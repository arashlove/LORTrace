# LOR labels: AEMO sources and checks

How the labels in `data/labels/` follow AEMO's own documents, and how they were checked.

## What AEMO's documents say

| What we do | AEMO source |
|---|---|
| Use the period written in the notice, not the time it was published | [Short Term Reserve Management, SO_OP_3703][op3703], section 2.1.3: a market notice gives the start of the first and the end of the last 30-minute period in which the condition exists |
| Treat a forecast as valid until it is updated or cancelled | SO_OP_3703, sections 2.1.1 to 2.1.3: AEMO issues notices to declare, update and cancel LOR conditions as new reserve forecasts are run |
| Read all times as NEM time (UTC+10, no daylight saving) | [Reserve Level Declaration Guidelines][guidelines], section 1.2.2: times are Australian Eastern Standard Time |
| Compare forecast LOR with actual LOR | [Quarterly LOR framework reports][q1], required by clause 4.8.4B of the National Electricity Rules, which list LOR conditions by effective period and say which forecasts became actual |

We read version 26 of SO_OP_3703 (30 November 2026) and version 3.0 of the guidelines
(26 June 2024). Both are newer than most of the notices used here.

## Why the AEMO forecast has high recall but many false alarms

- **It looks directly at reserves.** AEMO continuously compares forecast reserves with a
  trigger level based on the largest credible risks and its forecast uncertainty
  (guidelines, sections 2 to 5). An LOR condition is the same comparison, so the forecast
  and the ground truth measure the same thing.
- **Most actual LORs were forecast.** In the first quarter of 2022 AEMO reports that every
  actual LOR had a prior forecast ([Q1 2022][q1], section 4.4). In the second quarter,
  outside the market suspension, 24 of 31 did ([Q2 2022][q2], section 4.2). These are
  counts of conditions in all regions, at any lead time.
- **Many forecasts do not happen, partly by design.** A forecast asks the market to
  respond. AEMO says many did not become actual mainly because more generation was made
  available or demand turned out lower ([Q2 2022][q2] and [Q3 2022][q3], executive
  summaries).

AEMO does not publish a recall or precision figure like ours. The recall (0.639) and
precision (0.411) in this repository are our own calculation, on one-hour NSW1 windows,
using forecasts published at least 60 minutes ahead.

## Checks

**Raw notices**
- All 115 monthly files have exactly the same size as the files on AEMO's server, and each
  has the number of lines stated in its own footer.
- For January to July 2024 the notices were also collected from the AEMO website. All 3,963
  notices are in both sources, and all but one (an unrelated direction) have the same text.
  Publication times differ in 972 of them, usually by seconds and by at most about 7 minutes.

**Actual LOR, against AEMO's quarterly reports** ([Q1][q1], [Q2][q2], [Q3][q3], [Q4 2022][q4], [Q1 2023][q1-2023])
- From January 2022 to March 2023, every NSW day and level that AEMO lists as actual LOR is
  in the labels, and the labels have no others. `tests/test_labels.py` checks this. The
  reports leave out the market suspension (15 to 24 June 2022) from these lists.
- This check compares days and levels, not hours. It did not catch two separate LOR1 on
  6 July 2022 (12:30 to 13:30 and 17:30 to 18:00) that earlier versions of the labels had
  joined into one, because AEMO cancelled the first only after the second (notices 100049,
  100057, 100058 and 100059). A new declaration that starts after the open LOR was due to
  end now counts as a separate LOR. In NSW this changed 6 July 2022 (3 evaluation hours,
  255 to 252) and 16 June 2021 (9 training hours).
- For the suspension, AEMO gives only counts for NSW: 7 actual LOR2 and 5 actual LOR1. The
  labels have 7 and 6 intervals.
- Later reports were not checked.

**5-minute series**
- Compared with AEMO's monthly price and demand files for October 2021 to July 2024
  (298,080 intervals): demand matches in all of them and price in 99.91%.
- The other 259 intervals, mostly in June and November 2022, have more than one price
  record, and the pipeline's rule of keeping the last record picks a different one from
  AEMO's published price. They fall in 99 of the 22,602 evaluation hours.
- Temperature comes from Open-Meteo, not AEMO. All 97,209 hourly values from January 2015 to
  February 2026 match its Sydney data to within rounding.
- The other columns were not compared with their source.

## Known limits

- **Market suspension, 15 to 24 June 2022.** AEMO says it did not issue a notice for every
  LOR condition in this period, especially LOR1 ([Q2 2022][q2], section 4.2). Some real LOR
  hours may therefore be unlabelled.
- **17 June 2022.** Notice 98402, published at 21:18, gives the start of an actual LOR2 as
  15:00, although earlier notices had cancelled the LOR2 at 17:30 and the LOR1 at 18:30. We
  keep 15:00 because AEMO's later [RERT report][rert] gives the same period, 15:00 on 17
  June to 06:00 on 18 June.
- Regions other than NSW were not checked to the same extent.

[op3703]: https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/power_system_ops/procedures/so_op_3703-short-term-reserve-management.pdf
[guidelines]: https://www.aemo.com.au/-/media/Files/Electricity/NEM/Security_and_Reliability/Power_System_Ops/Reserve-Level-Declaration-Guidelines.pdf
[q1]: https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/power_system_ops/lack-of-reserve-framework-quarterly-reports/2022/q1-report.pdf
[q2]: https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/power_system_ops/lack-of-reserve-framework-quarterly-reports/2022/q2-report.pdf
[q3]: https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/power_system_ops/lack-of-reserve-framework-quarterly-reports/2022/q3-report.pdf
[q4]: https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/power_system_ops/lack-of-reserve-framework-quarterly-reports/2022/q4-report.pdf
[q1-2023]: https://www.aemo.com.au/-/media/files/electricity/nem/security_and_reliability/power_system_ops/lack-of-reserve-framework-quarterly-reports/2023/q1-report.pdf
[rert]: https://www.aemo.com.au/-/media/files/electricity/nem/emergency_management/rert/2022/rert-activation-quarterly-report-q2-2022.pdf
