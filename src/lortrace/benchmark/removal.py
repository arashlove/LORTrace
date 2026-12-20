"""Find the directions of a hidden state that carry a target, and remove them (CPU, numpy).

Iterative nullspace projection (INLP, Ravfogel et al., 2020): fit a linear probe, remove the
direction it uses, fit again on what is left, and repeat. Used by scripts/remove_shortage.py.
"""

from __future__ import annotations

import numpy as np


def split_weeks(weeks: np.ndarray, lor: np.ndarray) -> np.ndarray:
    """Give every window to half 0 or 1: whole weeks, with the LOR hours shared out evenly."""
    names, inverse = np.unique(weeks, return_inverse=True)
    n_lor = np.bincount(inverse, weights=np.asarray(lor, dtype=float))
    n_all = np.bincount(inverse)
    half = np.zeros(len(names), dtype=int)
    totals = np.zeros((2, 2))  # per half: LOR hours, windows
    for w in np.lexsort((-n_all, -n_lor)):  # largest first, to the half that has less
        pick = int(tuple(totals[1]) < tuple(totals[0])) if n_lor[w] else int(totals[1, 1] < totals[0, 1])
        half[w] = pick
        totals[pick] += n_lor[w], n_all[w]
    return half[inverse]


def principal(X: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The ``k`` largest singular triplets of ``X`` (fewer if its rank is lower)."""
    from scipy.linalg import eigh

    wide = X.shape[1] > X.shape[0]
    gram = X @ X.T if wide else X.T @ X  # the smaller of the two
    n = len(gram)
    values, vectors = eigh(gram, subset_by_index=[max(0, n - k), n - 1])
    keep = values > values[-1] * 1e-10
    S, V = np.sqrt(values[keep][::-1]), vectors[:, keep][:, ::-1]
    return (V, S, (X.T @ V / S).T) if wide else (X @ V / S, S, V.T)


def directions(H: np.ndarray, lor: np.ndarray, surplus: np.ndarray, rounds: int, k: int = 64
               ) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``H`` and an orthonormal basis (width, 2 * rounds) of what finds LOR and surplus.

    Each round adds the direction of a logistic probe for LOR and of a ridge probe for
    surplus, both fitted on the ``k`` largest whitened principal directions still left.
    """
    from sklearn.linear_model import LogisticRegression, Ridge

    H = np.asarray(H, dtype=np.float64)
    mean = H.mean(axis=0)
    centred = H - mean
    Q = np.zeros((H.shape[1], 0))
    for _ in range(rounds):
        left = centred - (centred @ Q) @ Q.T
        U, S, Vt = principal(left, k)
        T = U * np.sqrt(len(H))
        for probe, y in ((LogisticRegression(max_iter=2000), lor), (Ridge(alpha=1.0), surplus)):
            w = Vt.T @ (probe.fit(T, y).coef_.ravel() / S)
            for _ in range(2):  # twice, for numerical orthogonality
                w = w - Q @ (Q.T @ w)
            Q = np.column_stack([Q, w / np.linalg.norm(w)])
    return mean, Q


def remove(H: np.ndarray, mean: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Set the part of every row of ``H`` along ``Q`` to the value it has at ``mean``."""
    return H - ((H - mean) @ Q) @ Q.T
