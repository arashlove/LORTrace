"""Learning from the LOR labels of 2015-2021: samples, features, selection and fair comparison.

Everything is chosen inside the training years: settings are fitted on 2015-2020 and compared
on 2021, then the winner is fitted again on 2015-2021 and scored on later hours.
"""

from __future__ import annotations

from typing import Any, Callable

import numpy as np
import pandas as pd

from . import baselines as bl

INNER_YEAR = 2021  # settings are compared on this training year


def years(end_ts: np.ndarray) -> np.ndarray:
    return pd.to_datetime(end_ts).year.to_numpy()


def training_sample(lor: np.ndarray, n_normal: int, seed: int) -> np.ndarray:
    """Every LOR hour plus ``n_normal`` other hours at random, in time order."""
    normal = np.flatnonzero(~lor)
    n_normal = min(n_normal, len(normal))
    chosen = np.random.default_rng(seed).choice(normal, size=n_normal, replace=False)
    return np.sort(np.concatenate([np.flatnonzero(lor), chosen]))


def window_features(data: dict[str, np.ndarray]) -> np.ndarray:
    """The hour's numbers without an LLM: minimum, maximum, mean, last and change of each
    feature, plus hour of day, weekday and month."""
    X = data["X"]
    return np.hstack([X.min(1), X.max(1), X.mean(1), X[:, -1], X[:, -1] - X[:, 0], clock_features(data)])


def clock_features(data: dict[str, np.ndarray]) -> np.ndarray:
    """Hour of day and month as circles, and the weekday."""
    W = data["Wf"]
    hour, month = 2 * np.pi * W[:, :1] / 24, 2 * np.pi * W[:, 2:3] / 12
    return np.hstack([np.sin(hour), np.cos(hour), np.sin(month), np.cos(month), W[:, 1:2]])


def logistic(C: float, n_components: int | None = None):
    """Balanced logistic regression on standardised inputs, after PCA when the input is wide."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    steps = [StandardScaler()]
    if n_components:
        steps.append(PCA(n_components, random_state=0))
    return make_pipeline(*steps, LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def choose(candidates: dict[Any, tuple[Callable, np.ndarray]], lor: np.ndarray, year: np.ndarray):
    """Pick the setting with the best average precision on ``INNER_YEAR``.

    ``candidates`` maps a name to (function that builds a classifier, its inputs).
    Returns the name and every candidate's average precision.
    """
    from sklearn.metrics import average_precision_score

    fit, check = year < INNER_YEAR, year == INNER_YEAR
    result = {}
    for name, (build, inputs) in candidates.items():
        scores = build().fit(inputs[fit], lor[fit]).predict_proba(inputs[check])[:, 1]
        result[name] = float(average_precision_score(lor[check], scores))
    return max(result, key=result.get), result


def hits_by_level(flagged: np.ndarray, severity: np.ndarray) -> dict[str, int]:
    return {"lor1_hits": int((flagged & (severity == 1)).sum()),
            "lor2_hits": int((flagged & (severity >= 2)).sum())}


def recall_difference(a: Callable[[np.ndarray], np.ndarray], b: Callable[[np.ndarray], np.ndarray],
                      lor: np.ndarray, end_ts: np.ndarray, draws: int = 1000, seed: int = 0):
    """Recall of ``a`` minus ``b`` with a 95% interval, redrawing whole weeks.

    ``a`` and ``b`` take the redrawn row numbers and return which of them are flagged, so the
    number of alarms can follow the redraw.
    """
    week = pd.to_datetime(end_ts).to_period("W").astype(str).to_numpy()
    members = [np.flatnonzero(week == w) for w in np.unique(week)]
    rng, values = np.random.default_rng(seed), []
    for _ in range(draws):
        rows = np.concatenate([members[j] for j in rng.integers(len(members), size=len(members))])
        positive = lor[rows]
        if positive.any():
            values.append(((a(rows) & positive).sum() - (b(rows) & positive).sum()) / positive.sum())
    every = np.arange(len(lor))
    point = ((a(every) & lor).sum() - (b(every) & lor).sum()) / lor.sum()
    return float(point), *(float(v) for v in np.percentile(values, [2.5, 97.5]))


def top_flagger(scores: np.ndarray, forecast: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    """Flag as many of the redrawn hours as the AEMO forecast does, highest scores first."""
    return lambda rows: bl.flag_top(scores[rows], int(forecast[rows].sum()))
