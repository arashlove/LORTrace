"""Measures of hidden representations, for comparing backbones (CPU only, numpy).

Each function takes ``H``, one row per window, as collected by scripts/hidden_states.py.
The first three describe one model; ``linear_cka`` and ``svcca`` compare two models on
the same windows. ``sample_windows`` and ``depth_layers`` choose what is collected.
"""

from __future__ import annotations

import numpy as np


def sample_share(H: np.ndarray) -> float:
    """Share of the energy of ``H`` that differs between windows (the rest is shared by all).

    Sum of the per-dimension variances over the mean squared norm of a row: 0 when every row
    is the same vector, 1 when the rows have mean zero. Same as f = tr(Sigma) / (d e) in SADL
    (Sun et al., 2026).
    """
    H = np.asarray(H, dtype=np.float64)
    energy = (H**2).sum(axis=1).mean()
    return float(H.var(axis=0).sum() / energy) if energy > 0 else 0.0


def effective_rank(H: np.ndarray) -> float:
    """How many directions the differences between windows use (Roy & Vetterli, 2007).

    exp of the entropy of the normalised singular values of the centred ``H``: d for d
    equal directions, 1 when all the variation lies along one direction.
    """
    H = np.asarray(H, dtype=np.float64)
    s = np.linalg.svd(H - H.mean(axis=0), compute_uv=False)
    s = s[s > s.max() * 1e-12] if s.size and s.max() > 0 else s[:0]
    if s.size == 0:
        return 0.0
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def mean_cosine(H: np.ndarray) -> float:
    """Mean cosine between two different windows (not centred): near 1 when all rows point alike."""
    H = np.asarray(H, dtype=np.float64)
    U = H / np.maximum(np.linalg.norm(H, axis=1, keepdims=True), 1e-12)
    n = len(U)
    total = U.sum(axis=0)
    return float((total @ total - n) / (n * (n - 1)))


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """Linear CKA between two models' rows for the same windows (Kornblith et al., 2019).

    1 when one is a rotation and rescaling of the other; near 0 when unrelated. The two may
    have different widths.
    """
    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    X = X - X.mean(axis=0)
    Y = Y - Y.mean(axis=0)
    cross = np.linalg.norm(Y.T @ X) ** 2
    norm = np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y)
    return float(cross / norm) if norm > 0 else 0.0


def svcca(X: np.ndarray, Y: np.ndarray, k: int = 50) -> float:
    """Mean canonical correlation after keeping each model's top ``k`` principal directions.

    SVCCA (Raghu et al., 2017). The PCA step keeps CCA well posed when a model is wider than
    the number of windows. 1 when the two share the same top directions up to a linear map.
    """
    def top(U: np.ndarray) -> np.ndarray:
        U = np.asarray(U, dtype=np.float64)
        U = U - U.mean(axis=0)
        u, s, _ = np.linalg.svd(U, full_matrices=False)
        keep = min(k, int((s > s.max() * 1e-10).sum()) if s.size else 0)
        return u[:, :keep]

    qx, qy = top(X), top(Y)
    if qx.shape[1] == 0 or qy.shape[1] == 0:
        return 0.0
    corr = np.linalg.svd(qx.T @ qy, compute_uv=False)
    return float(np.clip(corr, 0, 1).mean())


def depth_layers(n_layers: int, fractions: list[float]) -> list[int]:
    """Index of the decoder layer whose output sits at each fraction of the depth (1.0 = last)."""
    return [min(n_layers - 1, max(0, round(f * n_layers) - 1)) for f in fractions]


def sample_windows(
    lor: np.ndarray, alarm_score: np.ndarray, n_alarms: int, n_normal: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Windows to collect, in time order, and the group of each.

    Groups: ``lor`` (every Actual LOR window), ``false alarm`` (the ``n_alarms`` highest
    ``alarm_score`` windows that are not LOR) and ``normal`` (``n_normal`` of the rest at random).
    """
    lor = np.asarray(lor, dtype=bool)
    order = np.argsort(-np.asarray(alarm_score), kind="stable")
    top = order[: int(n_alarms)]
    false_alarm = np.zeros(len(lor), dtype=bool)
    false_alarm[top] = True
    false_alarm &= ~lor
    rest = np.flatnonzero(~lor & ~false_alarm)
    rng = np.random.default_rng(seed)
    normal = rng.choice(rest, size=min(int(n_normal), len(rest)), replace=False)
    group = np.full(len(lor), "", dtype=object)
    group[lor] = "lor"
    group[false_alarm] = "false alarm"
    group[normal] = "normal"
    index = np.flatnonzero(group != "")
    return index, group[index].astype(str)
