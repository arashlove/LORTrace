import numpy as np
import pytest

from lortrace.benchmark import representations as rep


def gaussian(n=400, d=20, seed=0):
    return np.random.default_rng(seed).normal(size=(n, d))


def test_sample_share_is_zero_when_every_window_is_the_same():
    H = np.tile(np.arange(1.0, 6.0), (50, 1))
    assert rep.sample_share(H) == pytest.approx(0.0)
    assert rep.mean_cosine(H) == pytest.approx(1.0)


def test_a_large_shared_component_lowers_the_share_and_raises_the_cosine():
    H = gaussian()
    shifted = H + 50.0
    assert rep.sample_share(H) == pytest.approx(1.0, abs=0.01)
    assert rep.sample_share(shifted) < 0.01
    assert abs(rep.mean_cosine(H)) < 0.05
    assert rep.mean_cosine(shifted) > 0.99


def test_effective_rank_counts_the_directions_used():
    H = gaussian(n=2000, d=10)
    assert rep.effective_rank(H) == pytest.approx(10, rel=0.05)
    line = np.outer(np.random.default_rng(1).normal(size=300), np.ones(10))
    assert rep.effective_rank(line) == pytest.approx(1.0)
    assert rep.effective_rank(np.ones((5, 3))) == 0.0


def test_cka_and_svcca_ignore_rotation_and_scale_but_not_unrelated_data():
    X = gaussian(d=12)
    q, _ = np.linalg.qr(np.random.default_rng(2).normal(size=(12, 12)))
    Y = 3.0 * X @ q + 7.0
    assert rep.linear_cka(X, Y) == pytest.approx(1.0)
    assert rep.svcca(X, Y, k=12) == pytest.approx(1.0)
    Z = gaussian(d=12, seed=5)
    assert rep.linear_cka(X, Z) < 0.1
    assert rep.svcca(X, Z, k=12) < 0.2


def test_cka_works_for_models_of_different_width():
    X = gaussian(d=8)
    Y = np.hstack([X, np.zeros((len(X), 30))])
    assert rep.linear_cka(X, Y) == pytest.approx(1.0)


def test_depth_layers_picks_the_last_layer_of_each_quarter():
    assert rep.depth_layers(24, [0.25, 0.5, 0.75, 1.0]) == [5, 11, 17, 23]
    assert rep.depth_layers(26, [0.25, 0.5, 0.75, 1.0]) == [5, 12, 19, 25]


def test_sample_windows_keeps_every_lor_and_the_top_non_lor_alarms():
    lor = np.zeros(100, dtype=bool)
    lor[[3, 50]] = True
    score = np.arange(100.0)  # window 99 is the most suspicious
    index, group = rep.sample_windows(lor, score, n_alarms=5, n_normal=10, seed=0)
    chosen = dict(zip(index.tolist(), group.tolist()))
    assert [w for w, g in chosen.items() if g == "lor"] == [3, 50]
    assert sorted(w for w, g in chosen.items() if g == "false alarm") == [95, 96, 97, 98, 99]
    normal = [w for w, g in chosen.items() if g == "normal"]
    assert len(normal) == 10 and not set(normal) & {3, 50, 95, 96, 97, 98, 99}
    assert list(index) == sorted(index)
    again, _ = rep.sample_windows(lor, score, n_alarms=5, n_normal=10, seed=0)
    assert np.array_equal(index, again)
