import numpy as np
import pytest

from lortrace.benchmark import removal as rm


def planted(n=600, d=30, seed=0):
    """Rows where one direction carries surplus; LOR is the lowest surplus."""
    rng = np.random.default_rng(seed)
    surplus = rng.normal(size=n)
    axis = np.zeros(d)
    axis[3] = 1.0
    H = rng.normal(size=(n, d)) + 5.0
    H[:, 3] = 5.0 + 3.0 * surplus
    return H, surplus < -1.0, surplus, axis


def test_directions_are_orthonormal_and_include_the_planted_one():
    H, lor, surplus, axis = planted()
    mean, Q = rm.directions(H, lor, surplus, rounds=3)
    assert Q.shape == (30, 6)
    assert Q.T @ Q == pytest.approx(np.eye(6), abs=1e-8)
    assert np.linalg.norm(Q.T @ axis) > 0.99


def test_removal_hides_the_target_and_leaves_the_rest():
    H, lor, surplus, _ = planted()
    mean, Q = rm.directions(H, lor, surplus, rounds=1)
    left = rm.remove(H, mean, Q)
    fit = np.linalg.lstsq(np.column_stack([left, np.ones(len(left))]), surplus, rcond=None)[0]
    r = np.corrcoef(np.column_stack([left, np.ones(len(left))]) @ fit, surplus)[0, 1]
    assert r < 0.4
    other = np.eye(30) - Q @ Q.T
    assert left @ other == pytest.approx(H @ other)


def test_removal_commutes_with_averaging_over_tokens():
    H, lor, surplus, _ = planted()
    mean, Q = rm.directions(H, lor, surplus, rounds=2)
    tokens = H[:10]
    assert rm.remove(tokens, mean, Q).mean(axis=0) == pytest.approx(rm.remove(tokens.mean(axis=0), mean, Q))


def test_no_directions_changes_nothing():
    H, *_ = planted()
    assert rm.remove(H, H.mean(axis=0), np.zeros((30, 0))) == pytest.approx(H)


def test_split_weeks_keeps_weeks_whole_and_shares_the_lor_hours():
    weeks = np.repeat([f"w{i:02d}" for i in range(20)], 10)
    lor = np.zeros(200, dtype=bool)
    lor[:10] = lor[10:14] = lor[20:23] = lor[30:33] = True  # 10, 4, 3 and 3 hours
    half = rm.split_weeks(weeks, lor)
    assert all(len(set(half[weeks == w])) == 1 for w in set(weeks))
    assert lor[half == 0].sum() == lor[half == 1].sum() == 10
    assert abs((half == 0).sum() - (half == 1).sum()) <= 20


@pytest.mark.parametrize("shape", [(80, 30), (30, 80)])
def test_principal_matches_the_svd(shape):
    X = np.random.default_rng(1).normal(size=shape)
    U, S, Vt = rm.principal(X, 5)
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    assert S == pytest.approx(s[:5])
    assert (U * S) @ Vt == pytest.approx((u[:, :5] * s[:5]) @ vt[:5])
