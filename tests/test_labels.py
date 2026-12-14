"""Tests for the LOR label construction from AEMO market notices."""

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lortrace import labels

ISSUE = pd.Timestamp("2022-01-01 10:00")


@pytest.mark.parametrize("text, start, end", [
    ("From 1630 hrs 01/02/2022 to 2100 hrs 01/02/2022.", "2022-02-01 16:30", "2022-02-01 21:00"),
    ("From 1500 hrs to 1700 hrs 20/11/15.", "2015-11-20 15:00", "2015-11-20 17:00"),
    ("From 04/07/2016 1830 hrs to 1930 hrs", "2016-07-04 18:30", "2016-07-04 19:30"),
    ("09/06/2015: Trading Interval (TI) ending 1900 hrs.", "2015-06-09 18:30", "2015-06-09 19:00"),
    ("[1.] From 2300 hrs 01/02/2022 to 0100 hrs 02/02/2022.", "2022-02-01 23:00", "2022-02-02 01:00"),
])
def test_period_parser(text, start, end):
    found = [(s, e) for s, e, _ in labels.periods(text, ISSUE, None)]
    assert found == [(pd.Timestamp(start), pd.Timestamp(end))]


def test_decode_base64():
    assert labels.decode(base64.b64encode(b"From 1700 hrs").decode()) == "From 1700 hrs"


def _notices():
    rows = [
        (1, "2022-02-01 05:30", "Forecast Lack Of Reserve Level 1 (LOR1) in the NSW Region on 01/02/2022",
         "AEMO ELECTRICITY MARKET NOTICE From 1700 hrs 01/02/2022 to 1800 hrs 01/02/2022."),
        (2, "2022-02-01 16:52", "Actual Lack Of Reserve Level 1 (LOR1) in the NSW region - 01/02/2022",
         "AEMO ELECTRICITY MARKET NOTICE An Actual LOR1 condition has been declared for the NSW region from 1645 hrs."),
        (3, "2022-02-01 17:49", "Cancellation of Actual (LOR1) condition in the NSW region - 01/02/2022",
         "AEMO ELECTRICITY MARKET NOTICE The Actual LOR1 condition advised in AEMO Electricity Market Notice "
         "No. 2 is cancelled at 1745 hrs 01/02/2022"),
    ]
    raw = pd.DataFrame(rows, columns=["NOTICEID", "ISSUE_TIME", "TITLE", "TEXT"])
    return raw.assign(ISSUE_TIME=pd.to_datetime(raw.ISSUE_TIME))


def test_labels_use_stated_periods_not_publication_times():
    raw = _notices()
    notices = labels.parse_notices(labels.lor_notices(raw))
    actual = labels.actual_intervals(notices, [])
    forecast = labels.forecast_periods(notices, [])
    assert list(zip(actual.START, actual.END)) == [(pd.Timestamp("2022-02-01 16:45"), pd.Timestamp("2022-02-01 17:45"))]
    panel = labels.label_grid(raw, actual, forecast)
    nsw = panel[panel.REGIONID == "NSW1"].set_index("date")
    act, fc = nsw.index[nsw.ACTUAL > 0], nsw.index[nsw.FORECAST > 0]
    # interval-ending: start < t <= end
    assert (act[0], act[-1], len(act)) == (pd.Timestamp("2022-02-01 16:50"), pd.Timestamp("2022-02-01 17:45"), 12)
    assert (fc[0], fc[-1], len(fc)) == (pd.Timestamp("2022-02-01 17:05"), pd.Timestamp("2022-02-01 18:00"), 12)
    assert np.all(panel.loc[panel.REGIONID != "NSW1", ["ACTUAL", "FORECAST"]] == 0)


# NSW days with an actual LOR, by level, in AEMO's quarterly Lack of Reserve Framework Reports,
# January 2022 to March 2023. The reports leave out the market suspension, 15 to 24 June 2022.
AEMO_NSW_DAYS = {
    1: """2022-02-01 2022-02-17 2022-02-21 2022-05-04 2022-05-06 2022-05-07 2022-05-09 2022-05-10 2022-05-31
          2022-06-08 2022-06-10 2022-06-13 2022-06-14 2022-07-05 2022-07-06 2022-07-08 2022-07-09 2022-07-11
          2022-07-12 2022-07-14 2022-10-05 2022-12-05 2023-01-29 2023-02-02 2023-02-11 2023-03-06 2023-03-16
          2023-03-17 2023-03-18 2023-03-19""",
    2: "2022-06-13 2022-06-14 2023-03-06 2023-03-16",
}


@pytest.mark.parametrize("level", [1, 2])
def test_released_labels_match_aemo_quarterly_reports(level):
    path = Path(__file__).resolve().parents[1] / "data" / "labels" / "actual_intervals.csv"
    if not path.is_file():
        pytest.skip("data not downloaded: run scripts/download_assets.py --only data")
    a = pd.read_csv(path, parse_dates=["START"])
    a = a[(a.REGIONID == "NSW1") & (a.LEVEL == level) & (a.START >= "2022-01-01") & (a.START < "2023-04-01")]
    days = a.START.dt.strftime("%Y-%m-%d")
    days = set(days[(days < "2022-06-15") | (days > "2022-06-24")])
    assert days == set(AEMO_NSW_DAYS[level].split())


def test_late_cancellation_does_not_join_two_actual_lors():
    """As on 6 July 2022, when the first LOR1 was cancelled after the second had ended."""
    declared = ("AEMO ELECTRICITY MARKET NOTICE An Actual LOR1 condition has been declared for the NSW region "
                "from {} hrs. The Actual LOR1 condition is forecast to exist until {} hrs.")
    cancelled = ("AEMO ELECTRICITY MARKET NOTICE The Actual LOR1 Condition in the NSW Region advised in AEMO "
                 "Electricity Market Notice No.{} is cancelled at {} hrs 06/07/2022")
    title = "Actual Lack Of Reserve Level 1 (LOR1) in the NSW Region on 06/07/2022"
    raw = pd.DataFrame([
        (100049, "2022-07-06 12:49", title, declared.format(1230, 1600)),
        (100057, "2022-07-06 17:52", title, declared.format(1730, 1900)),
        (100058, "2022-07-06 18:19", "Cancellation of " + title, cancelled.format(100057, 1800)),
        (100059, "2022-07-06 18:24", "Cancellation of " + title, cancelled.format(100049, 1330)),
    ], columns=["NOTICEID", "ISSUE_TIME", "TITLE", "TEXT"])
    raw["ISSUE_TIME"] = pd.to_datetime(raw.ISSUE_TIME)
    actual = labels.actual_intervals(labels.parse_notices(labels.lor_notices(raw)), [])
    assert [(f"{a.START:%H:%M}", f"{a.END:%H:%M}") for a in actual.itertuples()] == [("12:30", "13:30"), ("17:30", "18:00")]
