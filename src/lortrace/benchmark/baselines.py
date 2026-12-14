"""Simple non-LLM baselines on the same windows, plus metrics at a fixed number of alarms (CPU only)."""

from __future__ import annotations

from typing import Any

import numpy as np


def lowest_surplus(split: dict[str, np.ndarray], per_step_features: list[str]) -> np.ndarray:
    """Score = minus the lowest surplus (``reserve_margin``) in the window. Nothing is fitted."""
    return -split["X"][:, :, per_step_features.index("reserve_margin")].min(axis=1)


def window_table(split: dict[str, np.ndarray]) -> np.ndarray:
    """One row per window with the values the LLMs read: z-scores to one decimal, then the window fields."""
    x = np.round(split["X"], 1)
    return np.hstack([x.reshape(len(x), -1), split["Wf"]])


def isolation_forest(train: np.ndarray, evaluation: np.ndarray, seed: int) -> np.ndarray:
    """Isolation Forest with scikit-learn's default settings; a higher score is more unusual."""
    from sklearn.ensemble import IsolationForest

    forest = IsolationForest(random_state=seed, n_jobs=-1).fit(train)
    return -forest.score_samples(evaluation)


def flag_top(scores: np.ndarray, n: int) -> np.ndarray:
    """Flag exactly the ``n`` highest scores (ties broken by time)."""
    flagged = np.zeros(len(scores), dtype=bool)
    flagged[np.argsort(-scores, kind="stable")[:n]] = True
    return flagged


def alarm_metrics(flagged: np.ndarray, positive: np.ndarray) -> dict[str, Any]:
    """Precision, recall and F1 of a yes/no detector."""
    hits, alarms, total = int((flagged & positive).sum()), int(flagged.sum()), int(positive.sum())
    return {
        "alarms": alarms,
        "hits": hits,
        "precision": hits / alarms if alarms else float("nan"),
        "recall": hits / total if total else float("nan"),
        "f1": 2 * hits / (alarms + total) if alarms + total else float("nan"),
    }


def score_metrics(scores: np.ndarray, positive: np.ndarray, n_alarms: int) -> dict[str, Any]:
    """Ranking metrics, and precision/recall/F1 when the ``n_alarms`` highest scores are flagged."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    return {
        "roc_auc": float(roc_auc_score(positive, scores)),
        "average_precision": float(average_precision_score(positive, scores)),
        **alarm_metrics(flag_top(scores, n_alarms), positive),
    }
