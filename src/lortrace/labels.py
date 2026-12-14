"""Build the Actual and Forecast Lack-of-Reserve (LOR) labels from AEMO market notices.

The notice body (``REASON``, Base64) states the period each notice is about. Labels
use those stated periods, never the time the notice was published.

Conventions
- Times are NEM time (UTC+10). Timestamps are interval-ending, like the AEMO dispatch
  data: the row at ``t`` covers the five minutes up to ``t``, so a flag at ``t`` means
  ``start < t <= end``.
- The forecast label at ``t`` is the highest level for ``t`` among the latest forecasts
  published at least ``horizon`` minutes before ``t``.
- An update replaces the notice it refers to and a cancellation withdraws it. Partial
  cancellations are treated as full ones.
- An actual LOR that was never cancelled ends at the time its notice said it was
  forecast to exist until.
- Level 0 means no notice was parsed for that time; unmatched notices are listed in
  ``needs_review.csv``.
- Typing mistakes in AEMO's own notices are corrected in ``NOTICE_FIXES``, each with
  its reason.

The AEMO documents behind these rules are listed in ``docs/lor_labels.md``.
Used by ``scripts/build_labels.py``.
"""

from __future__ import annotations

import base64
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["NSW1", "QLD1", "SA1", "TAS1", "VIC1"]
LAST = "2024-07-30 23:55"  # end of the released labels
BASELINE_MINUTES = 60  # forecast labels: published at least this long before the interval

# Mistakes in the notices themselves, found by reading them. (notice, field, wrong, right, reason)
NOTICE_FIXES = [
    (104223, 'TEXT', 'No. 104221 is cancelled at 1745 hrs 05/10/2022', 'No. 104222 is cancelled at 1745 hrs 05/12/2022',
     'cites an SA direction and the wrong month; 104222 is the NSW LOR1 it cancels'),
    (108041, 'TEXT', 'cancelled at 1813 hrs', 'cancelled at 0813 hrs', 'published at 08:14'),
    (108165, 'TEXT', 'cancelled at 2145 hrs', 'cancelled at 2045 hrs', 'published at 20:45; corrected by AEMO in 108172'),
    (107729, 'TEXT', 'From 1730 hrs 2000 hrs', 'From 1730 hrs to 2000 hrs', 'missing "to"'),
    (94447, 'TITLE', 'NSW region - 01/02/2022', 'QLD region - 02/02/2022', 'the body declares QLD'),
    (102137, 'TITLE', 'Update of the suspect', 'Cancellation of the suspect', 'AEMO found forecast 102136 invalid'),
]
INVALID = [110458]     # AEMO calls this forecast invalid in the notice itself


# ----------------------------------------------------------------------------- load and decode


def decode(s):
    try:
        return base64.b64decode(s, validate=True).decode('utf-8', 'replace')
    except Exception:
        return str(s)


def load_notices(zip_dir: Path, extra_csv: Path) -> pd.DataFrame:
    """Every notice, decoded and with the corrections in ``NOTICE_FIXES`` applied."""
    frames = []
    for z in sorted(Path(zip_dir).glob("*.zip")):
        with zipfile.ZipFile(z) as zf:
            for name in zf.namelist():
                d = pd.read_csv(zf.open(name), header=1, low_memory=False)
                frames.append(d[d["I"] == "D"])
    if not frames:
        raise FileNotFoundError(f"no notice ZIPs in {zip_dir}")
    extra = pd.read_csv(extra_csv)  # plain-text notices, January to September 2024
    # ZIP rows come first, so they win where both sources hold the same notice
    raw = pd.concat(frames + [extra], ignore_index=True)
    raw['NOTICEID'] = raw.NOTICEID.astype(int)
    raw = raw.drop_duplicates('NOTICEID').reset_index(drop=True)
    raw['ISSUE_TIME'] = pd.to_datetime(raw.EFFECTIVEDATE, format='mixed')   # ZIPs use /, the CSV uses -
    raw['TITLE'] = raw.EXTERNALREFERENCE.fillna('')
    raw['TEXT'] = raw.REASON.fillna('').map(decode).str.replace(r'\s+', ' ', regex=True).str.strip()
    for nid, field, wrong, right, why in NOTICE_FIXES:
        hit = raw.NOTICEID == nid
        assert hit.sum() == 1 and raw.loc[hit, field].str.contains(wrong, regex=False).all(), nid
        raw.loc[hit, field] = raw.loc[hit, field].str.replace(wrong, right, regex=False)
    raw = raw[~raw.NOTICEID.isin(INVALID)].reset_index(drop=True)
    return raw


def lor_notices(raw: pd.DataFrame) -> pd.DataFrame:
    """The notices that declare, update or cancel an LOR condition, in publication order."""
    lor = raw[raw.TITLE.str.contains(r'LOR|Lack Of Reserve', case=False)
              | raw.TEXT.str.contains(r'\bLOR ?[123]\b|Lack Of Reserve (?:Level )?[123]', case=False)]
    lor = lor[lor.TITLE.str.contains(r'LOR|Lack Of Reserve', case=False)
              | lor.TEXT.str.contains(r'(?:Forecast|Actual) (?:LOR|Lack Of Reserve)', case=False)]
    return lor.sort_values(['ISSUE_TIME', 'NOTICEID'])


# ----------------------------------------------------------------------------- dates, times and periods

MONTH = r'(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*'
DATE_RE = re.compile(rf'\b(\d{{1,2}})[/.](\d{{1,2}})[/.](\d{{4}}|\d{{2}})\b'
                     rf'|\b(\d{{1,2}})(?:st|nd|rd|th)?[ -]({MONTH})\b[ ,-]*(\d{{4}}|\d{{2}}\b(?! ?hrs))?', re.I)
TIME_RE = re.compile(r'\b(\d{1,2}):?(\d{2}) ?(?:hrs?|hours|h)\b\.?|\b(\d{1,2}):(\d{2})\b', re.I)

def tokenise(text, year):
    """Replace dates with <Dn> and times with <Tn>; return the values."""
    text = re.sub(r'\b(?:Mon|Tues?|Wed(?:nes)?|Thur?s?|Fri|Satur|Sun)(?:day)?\b,?', '', text, flags=re.I)
    dates, times = [], []
    text = re.sub(r'\bto(?=\d)', 'to ', text, flags=re.I)
    text = re.sub(r'\b(\d\d/\d\d)/\d\d/(\d{4})\b', r'\1/\2', text)
    def date_sub(m):
        try:
            if m.group(1):
                d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
            else:
                d, mo = int(m.group(4)), pd.Timestamp(f'1 {m.group(5)[:3]} 2000').month
                y = int(m.group(6) or year)
            dates.append(pd.Timestamp(y + 2000 if y < 100 else y, mo, d))
        except ValueError:
            return m.group(0)
        return f' <D{len(dates) - 1}> '
    def time_sub(m):
        h, mi = int(m.group(1) or m.group(3)), int(m.group(2) or m.group(4))
        if h > 24 or mi > 59:
            return m.group(0)
        times.append(pd.Timedelta(hours=h, minutes=mi))
        return f' <T{len(times) - 1}> '
    text = DATE_RE.sub(date_sub, text)
    text = TIME_RE.sub(time_sub, text)
    # ranges written "1500 - 1700 hrs" leave the first time bare
    def bare(m):
        h, mi = int(m.group(1)[:2]), int(m.group(1)[2:])
        if h > 24 or mi > 59:
            return m.group(0)
        times.append(pd.Timedelta(hours=h, minutes=mi))
        return f'<T{len(times) - 1}>{m.group(2)}'
    text = re.sub(r'\b([0-2]\d[0-5]\d)(\s*(?:to|-)\s*<T)', bare, text)
    text = re.sub(r'\b([0-2]\d[0-5]\d)(\s*<D)', bare, text)    # '1230 23/01/2020'
    return re.sub(r'\s+', ' ', text), dates, times

D, T = r'<D(\d+)>', r'<T(\d+)>'
GAP = r'[\s,:;.]*(?:on\s+|at\s+)?'
RANGE = re.compile(rf'(?:{D}{GAP})?(?:from\s+)?(?:{D}{GAP})?{T}{GAP}(?:{D}{GAP})?(?:to|until|-|–)\s*'
                   rf'(?:{D}{GAP})?{T}(?:{GAP}{D})?', re.I)
TI = re.compile(rf'(?:trading interval|\bTI\b)[\s()TI]*ending\s*{T}(?:\s*(?:to|and|-)\s*(?:the\s+)?(?:TI|trading interval)?\s*(?:ending)?\s*{T})?', re.I)

def periods(text, issue, title_date):
    """List of (start, end, position in the tokenised text)."""
    tok, dates, times = tokenise(text, issue.year)
    default = title_date if title_date is not None else issue.normalize()
    def last_date(pos):
        found = re.findall(D, tok[:pos])
        return dates[int(found[-1])] if found else default
    out = []
    for m in RANGE.finditer(tok):
        before = tok[max(0, m.start() - 60):m.start()].lower()
        if 'intervention' in before or 'published' in before:
            continue
        pre_a, pre_b, t1, mid_a, mid_b, t2, post = m.groups()
        sd = next((dates[int(i)] for i in (pre_b, pre_a, mid_a) if i is not None), None)
        ed = next((dates[int(i)] for i in (mid_b, post) if i is not None), None)
        base = sd if sd is not None else ed if ed is not None else last_date(m.start())
        s = base + times[int(t1)]
        e = (ed if ed is not None else base) + times[int(t2)]
        if e <= s:
            if sd is None:
                s -= pd.Timedelta('1D')
            else:
                e += pd.Timedelta('1D')
        if e - s > pd.Timedelta('3D') and sd is not None:     # typo in the end date
            e = sd + times[int(t2)]
        if pd.Timedelta(0) < e - s <= pd.Timedelta('3D'):
            out.append((s, e, m.start()))
    if not out:
        for m in TI.finditer(tok):          # pre-2021 half-hour "trading interval ending"
            day = last_date(m.start())
            first = day + times[int(m.group(1))]
            last = day + times[int(m.group(2) or m.group(1))]
            if first <= last:
                out.append((first - pd.Timedelta('30min'), last, m.start()))
    return out

def stated_time(text, issue, phrase):
    """Time following a phrase such as 'cancelled at' or 'from'."""
    tok, dates, times = tokenise(text, issue.year)
    m = re.search(rf'{phrase}{GAP}(?:{D}{GAP})?{T}(?:{GAP}{D})?', tok, re.I)
    if not m:
        return None
    day = m.group(1) if m.group(1) is not None else m.group(3)
    if day is not None:
        return dates[int(day)] + times[int(m.group(2))]
    t = issue.normalize() + times[int(m.group(2))]
    return t - pd.Timedelta('1D') if t - issue > pd.Timedelta('12h') else t


# ----------------------------------------------------------------------------- one record per notice

REGION_PAT = {'NSW1': r'\bNSW1?\b|New South Wales', 'QLD1': r'\bQLD1?\b|Queensland', 'SA1': r'\bSA1?\b|South Aust',
              'TAS1': r'\bTAS1?\b|Tasmania', 'VIC1': r'\bVIC1?\b|Victoria'}
LEVEL_PAT = r'LOR ?([123])|Reserve(?: Level)?s? ([123])\b'

def mentions(pattern_map, text):
    return [k for k, p in pattern_map.items() if re.search(p, text, re.I)]

def levels_in(text):
    return sorted({int(a or b) for a, b in re.findall(LEVEL_PAT, text, re.I)})

def parse(n):
    title, text, issue = n.TITLE, n.TEXT, n.ISSUE_TIME
    body = re.sub(r'^.*?ELECTRICITY MARKET NOTICE', '', text, flags=re.I).strip()
    body = re.sub(r'\bthe(?=(?:NSW|QLD|VIC|SA|TAS)\b)', 'the ', body)
    head = title.upper()
    action = ('CANCEL' if 'CANCEL' in head else
              'UPDATE' if 'UPDATE' in head or re.search(r'has been updated|is updated', body, re.I) else 'DECLARE')
    cancelled_in_body = re.search(r'\b(?:is|are|has been|have been|was|were) (?:now )?cancell?ed|^(?:.{0,120})?cancellation of', body, re.I)
    if cancelled_in_body and not periods(body, issue, None):
        action = 'CANCEL'
    if 'FORECAST' in head:
        kind = 'FORECAST'
    elif 'ACTUAL' in head:
        kind = 'ACTUAL'
    elif 'PASA' in head:
        kind = 'FORECAST'
    else:
        kind = 'ACTUAL' if re.search(r'\bactual\b', body, re.I) else 'FORECAST' if re.search(r'forecast|PASA', body, re.I) else None
    regions = mentions(REGION_PAT, title) or mentions(REGION_PAT, body)
    levels = levels_in(title) or levels_in(body)
    refs = []
    for m in re.finditer(r'(?:Market Notices?|\bMN)(?:\(s\))?[\s.]*(?:No|Number|ID)?(?:\(s\))?[\s.:]*((?:\d{4,6}(?:\s*(?:,|and|&)\s*(?:No\.?\s*)?)?)+)', body, re.I):
        refs += [int(x) for x in re.findall(r'\d{4,6}', m.group(1))]
    dm = DATE_RE.search(title)
    title_date = None
    if dm:
        _, dates, _ = tokenise(dm.group(0), issue.year)
        title_date = dates[0] if dates else None
    found = [] if action == 'CANCEL' else periods(body, issue, title_date)
    tok = tokenise(body, issue.year)[0]
    rows = []
    for s, e, pos in found:
        # if several levels or regions are named, use the closest one before the period
        def closest(options, patterns):
            if len(options) == 1:
                return options[0]
            hits = [(m.start(), o) for o in options for m in re.finditer(patterns(o), tok[:pos], re.I)]
            return max(hits)[1] if hits else None
        level = closest(levels, lambda o: rf'LOR ?{o}|Level {o}') if levels else None
        region = closest(regions, lambda o: REGION_PAT[o]) if regions else None
        rows.append((s, e, level, region))
    return dict(NOTICEID=int(n.NOTICEID), ISSUE_TIME=issue, ACTION=action, KIND=kind, REGIONS=regions, LEVELS=levels,
                REFS=[r for r in refs if r != int(n.NOTICEID)], PERIODS=rows, TITLE=title, TEXT=body)

NEW_DECL = re.compile(r'(?<=.{40})\b(?:An? |AEMO declares an? )(?:Actual|Forecast) (?:LOR ?[123]|Lack Of Reserve)', re.I)

def split(n):
    first = parse(n)
    m = NEW_DECL.search(first['TEXT'])
    if first['ACTION'] != 'CANCEL' or not m:
        return [first]
    tail = first['TEXT'][m.start():]
    found = periods(tail, n.ISSUE_TIME, None)
    levels = levels_in(tail[:120])
    second = dict(first, ACTION='DECLARE', LEVELS=levels, REFS=[], TEXT=tail,
                  PERIODS=[(a, b, levels[0] if levels else None,
                            first['REGIONS'][0] if len(first['REGIONS']) == 1 else None) for a, b, _ in found])
    head = first['TEXT'][:m.start()]
    first.update(LEVELS=levels_in(head) or first['LEVELS'], TEXT=head)
    return [first, second]


def parse_notices(lor: pd.DataFrame) -> list[dict]:
    """One record per notice: type, level, region, stated periods and referenced notices."""
    notices = [x for n in lor.itertuples() for x in split(n)]
    kind_of = {}
    for n in notices:
        if n['KIND'] is None:
            n['KIND'] = next((kind_of[r] for r in n['REFS'] if r in kind_of), None)
        kind_of[n['NOTICEID']] = n['KIND']
    return notices


# ----------------------------------------------------------------------------- forecasts and actuals


def flag(review: list[dict], n: dict, reason: str) -> None:
    review.append(dict(NOTICEID=n['NOTICEID'], ISSUE_TIME=n['ISSUE_TIME'], KIND=n['KIND'], ACTION=n['ACTION'],
                           REASON=reason, TITLE=n['TITLE'], TEXT=n['TEXT']))


def link(n, live):
    """Episodes this notice acts on: by notice number first, then by region and level."""
    by_ref = [ep for ep in live if ep['ids'] & set(n['REFS'])
              and (not n['REGIONS'] or ep['region'] in n['REGIONS'])
              and (not n['LEVELS'] or ep['level'] in n['LEVELS'])]
    if by_ref:
        return by_ref, 'reference'
    fallback = [ep for ep in live if ep['region'] in n['REGIONS'] and ep['level'] in n['LEVELS']
                and ep['until'] > n['ISSUE_TIME']]
    return fallback, 'region+level'


def forecast_periods(notices: list[dict], review: list[dict]) -> pd.DataFrame:
    """Every version of every forecast period, with when it was issued and superseded."""
    versions, episodes = [], []
    for n in notices:
        if n['KIND'] != 'FORECAST':
            if n['KIND'] is None:
                flag(review, n, 'cannot tell actual from forecast')
            continue
        live = [ep for ep in episodes if ep['live']]
        good = [p for p in n['PERIODS'] if p[2] and p[3]]
        if not good and n['ACTION'] != 'CANCEL' and re.search(r'extended (?:to|until)', n['TEXT'], re.I):
            new_end = stated_time(n['TEXT'], n['ISSUE_TIME'], r'extended (?:to|until)')
            old = link(n, live)[0]
            if new_end is not None and old:
                last = max(old[-1]['current'], key=lambda r: r['END'])
                good = [(last['START'], new_end, last['LEVEL'], last['REGIONID'])]
                n['ACTION'] = 'UPDATE'
        if n['ACTION'] == 'DECLARE':
            targets = []
        else:
            targets = link(n, live)[0]
            if n['ACTION'] == 'CANCEL' and not targets:
                closed = any(ep['ids'] & set(n['REFS']) for ep in episodes)
                flag(review, n, 'cancellation of a forecast already closed' if closed else 'cancellation matches no open forecast')
        if n['ACTION'] != 'CANCEL' and not good:
            flag(review, n, 'no period, level or region found')
            continue                     # keep the earlier version open
        for ep in targets:
            for v in ep['current']:
                v['SUPERSEDED'] = n['ISSUE_TIME']
            ep['live'] = False
        for region, level in sorted({(p[3], p[2]) for p in good}):
            rows = [dict(NOTICEID=n['NOTICEID'], REGIONID=region, LEVEL=level, ISSUE_TIME=n['ISSUE_TIME'],
                         SUPERSEDED=pd.NaT, START=s, END=e, ACTION=n['ACTION'])
                    for s, e, lv, rg in good if (rg, lv) == (region, level)]
            versions += rows
            ids = {n['NOTICEID']}
            for ep in targets:
                if (ep['region'], ep['level']) == (region, level):
                    ids |= ep['ids']
            episodes.append(dict(ids=ids, region=region, level=level, live=True, current=rows,
                                 until=max(r['END'] for r in rows)))
    return pd.DataFrame(versions)


def actual_intervals(notices: list[dict], review: list[dict]) -> pd.DataFrame:
    """One interval per actual LOR declaration, closed by its cancellation."""
    actual, open_eps, closed_ids = [], [], set()
    for n in notices:
        if n['KIND'] != 'ACTUAL':
            continue
        issue = n['ISSUE_TIME']
        if n['ACTION'] == 'CANCEL':
            end = stated_time(n['TEXT'], issue, r'cancell?ed(?:\s+effective)?(?:\s+from)?(?:\s+at)?') or issue
            targets, how = link(n, open_eps)
            if how == 'region+level':      # no usable notice number: only the latest recent one
                recent = [ep for ep in targets if pd.Timedelta(0) < end - ep['START'] <= pd.Timedelta('48h')]
                targets = recent[-1:]
            targets = [ep for ep in targets if end - ep['START'] <= pd.Timedelta('7D')]
            if not targets:
                flag(review, n, 'cancellation of an actual LOR already closed' if closed_ids & set(n['REFS'])
                     else 'cancellation matches no open actual LOR')
            for ep in targets:
                if end > ep['START']:
                    actual.append(dict(REGIONID=ep['region'], LEVEL=ep['level'], START=ep['START'], END=end,
                                       NOTICEID=min(ep['ids']), CANCEL_ID=n['NOTICEID'], END_SOURCE='cancellation'))
                open_eps.remove(ep)
                closed_ids |= ep['ids']
            continue
        if not n['REGIONS'] or not n['LEVELS']:
            flag(review, n, 'no level or region found')
            continue
        start = n['PERIODS'][0][0] if n['PERIODS'] else stated_time(n['TEXT'], issue, r'\bfrom')
        expected = n['PERIODS'][0][1] if n['PERIODS'] else None
        until = expected or stated_time(n['TEXT'], issue, r'exist until')     # when it is expected to be over
        for region in n['REGIONS']:
            for level in n['LEVELS'][-1:]:
                same = [ep for ep in open_eps if ep['region'] == region and ep['level'] == level
                        and (ep['ids'] & set(n['REFS']) or issue - ep['START'] < pd.Timedelta('12h'))]
                # A new declaration that starts after the open one was due to end is a separate LOR,
                # even if the first has not been cancelled yet (AEMO sometimes cancels late).
                if same and n['ACTION'] == 'DECLARE' and not n['REFS'] and start and same[-1]['due'] \
                        and start > same[-1]['due']:
                    same = []
                if same:
                    same[-1]['ids'].add(n['NOTICEID'])
                    same[-1]['expected'] = expected or same[-1]['expected']
                    same[-1]['due'] = until or same[-1]['due']
                else:
                    open_eps.append(dict(ids={n['NOTICEID']}, region=region, level=level, START=start or issue,
                                         expected=expected, due=until, until=pd.Timestamp.max))
    for ep in open_eps:
        n = next(x for x in notices if x['NOTICEID'] == min(ep['ids']))
        if ep['expected'] is None:           # "is forecast to exist until 0730 hrs"
            end = stated_time(n['TEXT'], n['ISSUE_TIME'], r'exist until')
            if end is not None:
                ep['expected'] = end if end > ep['START'] else end + pd.Timedelta('1D')
        if ep['expected'] is not None:
            actual.append(dict(REGIONID=ep['region'], LEVEL=ep['level'], START=ep['START'], END=ep['expected'],
                               NOTICEID=n['NOTICEID'], CANCEL_ID=None, END_SOURCE='expected end, not confirmed'))
        flag(review, n, 'actual LOR never cancelled' + (' (stated end used)' if ep['expected'] is not None else ' (left out)'))
    return pd.DataFrame(actual).sort_values(["REGIONID", "START"])


# ----------------------------------------------------------------------------- five-minute labels


def _paint(times: np.ndarray, level: np.ndarray, start, end, value: int) -> None:
    # 'right' because timestamps are interval-ending: start < t <= end
    a, b = np.searchsorted(times, [start, end], "right")
    if b > a:
        level[a:b] = np.maximum(level[a:b], value)


def label_grid(raw: pd.DataFrame, actual: pd.DataFrame, forecast: pd.DataFrame,
               horizon: int = BASELINE_MINUTES) -> pd.DataFrame:
    """Highest actual and forecast LOR level on the 5-minute grid, per region."""
    grid = pd.date_range(raw.ISSUE_TIME.min().normalize(), LAST, freq="5min")
    times, lag = grid.values, pd.Timedelta(minutes=horizon)
    panels = []
    for region in REGIONS:
        act, fc = np.zeros(len(grid), "int8"), np.zeros(len(grid), "int8")
        for r in actual[actual.REGIONID == region].itertuples():
            _paint(times, act, r.START.to_datetime64(), r.END.to_datetime64(), r.LEVEL)
        for r in forecast[forecast.REGIONID == region].itertuples():
            lo = max(r.START, r.ISSUE_TIME + lag)
            hi = r.END if pd.isna(r.SUPERSEDED) else min(r.END, r.SUPERSEDED + lag)
            if hi > lo:
                _paint(times, fc, lo.to_datetime64(), hi.to_datetime64(), r.LEVEL)
        panels.append(pd.DataFrame({"date": grid, "REGIONID": region, "ACTUAL": act, "FORECAST": fc}))
    return pd.concat(panels, ignore_index=True).sort_values(["date", "REGIONID"], ignore_index=True)


def one_hot(panel: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Columns ``date, <kind>_LOR1..3, REGIONID`` as read by the preprocessing."""
    out = pd.DataFrame({"date": panel.date})
    for level in (1, 2, 3):
        out[f"{kind}_LOR{level}"] = (panel[kind] == level).astype("int8")
    out["REGIONID"] = panel.REGIONID
    return out


def build_labels(zip_dir: Path, extra_csv: Path, horizon: int = BASELINE_MINUTES) -> dict[str, pd.DataFrame]:
    """Run every step; return the tables keyed by output file name."""
    raw = load_notices(zip_dir, extra_csv)
    notices = parse_notices(lor_notices(raw))
    review: list[dict] = []
    forecast = forecast_periods(notices, review)
    actual = actual_intervals(notices, review)
    panel = label_grid(raw, actual, forecast, horizon)
    return {
        "actual_intervals.csv": actual,
        "forecast_periods.csv": forecast,
        "needs_review.csv": pd.DataFrame(review),
        "Actual_LOR_Final.csv.xz": one_hot(panel, "ACTUAL"),
        "FORECAST_LOR_Final.csv.xz": one_hot(panel, "FORECAST"),
    }
