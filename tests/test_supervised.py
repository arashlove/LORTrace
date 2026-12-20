import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lortrace.benchmark import supervised as sv

ROOT = Path(__file__).resolve().parents[1]
HOUR = 3_600_000_000_000


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sample_keeps_every_lor_hour_and_is_repeatable():
    lor = np.zeros(500, dtype=bool)
    lor[[3, 50, 499]] = True
    rows = sv.training_sample(lor, 100, seed=1)
    assert len(rows) == len(set(rows)) == 103 and lor[rows].sum() == 3 and (np.diff(rows) > 0).all()
    assert np.array_equal(rows, sv.training_sample(lor, 100, seed=1))


def test_settings_are_chosen_on_2021_only():
    rng = np.random.default_rng(0)
    year = np.repeat([2019, 2020, 2021, 2022], 200)
    lor = rng.random(800) < 0.2
    good = lor[:, None] + rng.normal(0, 0.3, (800, 1))
    late = rng.normal(size=(800, 1))
    late[year == 2022] += 10 * lor[year == 2022, None]  # helps only in 2022: must not be chosen
    best, table = sv.choose({"good": (lambda: sv.logistic(1.0), good), "late": (lambda: sv.logistic(1.0), late)},
                            lor, year)
    assert best == "good" and table["good"] > table["late"]


def test_recall_difference_is_zero_for_equal_detectors():
    end = np.arange(24 * 70) * HOUR
    lor = np.zeros(len(end), dtype=bool)
    lor[::50] = True
    flag = lambda rows: lor[rows]  # noqa: E731
    assert sv.recall_difference(flag, flag, lor, end, draws=50) == (0.0, 0.0, 0.0)
    nothing = lambda rows: np.zeros(len(rows), dtype=bool)  # noqa: E731
    assert sv.recall_difference(flag, nothing, lor, end, draws=50) == (1.0, 1.0, 1.0)


def test_balanced_batches_mix_both_groups():
    lor = np.zeros(100, dtype=bool)
    lor[:5] = True
    batches = script("learn_lor").balanced_batches(lor, 30, 8, 0.25, np.random.default_rng(0))
    assert len(batches) == 30 and all(len(b) == 8 and lor[b].sum() == 2 for b in batches)
    assert set(np.concatenate(batches)[lor[np.concatenate(batches)]]) == set(range(5))


# ------------------------------------------------------------------ JEPA


def grid_data(n=60, missing=(10, 11)):
    at = np.setdiff1d(np.arange(n), missing)
    start = pd.Timestamp("2021-01-01 01:00").value
    return {"X": np.ones((len(at), 12, 8), dtype=np.float32), "end_ts": start + at * HOUR,
            "actual_sev": (at == 20).astype(np.int8)}


def test_missing_hours_are_flagged_on_the_grid():
    pytest.importorskip("torch")
    from lortrace.benchmark.jepa import hourly_grid

    grid = hourly_grid(grid_data())
    assert len(grid["tokens"]) == 60 and np.flatnonzero(~grid["present"]).tolist() == [10, 11]
    assert grid["tokens"][10, :96].sum() == 0 and grid["tokens"][10, -1] == 1 and grid["tokens"][9, -1] == 0
    assert grid["severity"][20] == 1 and grid["severity"].sum() == 1


def test_event_within_counts_only_the_hours_ahead():
    pytest.importorskip("torch")
    from lortrace.benchmark.jepa import event_within

    event = np.zeros(20, dtype=bool)
    event[10] = True
    y = event_within(event, 3)
    assert y[10].tolist() == [False, False, False]  # the current hour does not count
    assert y[9].tolist() == [True, True, True]
    assert y[8].tolist() == [False, True, True] and y[6].tolist() == [False, False, False]


def test_the_encoder_does_not_see_hours_after_t_and_the_risk_only_grows():
    torch = pytest.importorskip("torch")
    from lortrace.benchmark import jepa

    torch.manual_seed(0)
    tokens = torch.randn(80, 10)
    encoder = jepa.Encoder(10, width=32).eval()
    t = torch.tensor([40])
    before = encoder.past(jepa.contexts(tokens, t, 24))
    changed = tokens.clone()
    changed[41:] += 5
    assert torch.equal(before, encoder.past(jepa.contexts(changed, t, 24)))
    changed[40] += 5
    assert not torch.allclose(before, encoder.past(jepa.contexts(changed, t, 24)))
    # The target summary ignores hours past its length.
    future = torch.randn(1, 6, 10)
    longer = future.clone()
    longer[:, 3:] += 5
    three = torch.tensor([3])
    assert torch.allclose(encoder.future(future, three), encoder.future(longer, three), atol=1e-5)
    p = 1 - jepa.Head(jepa.Predictor(32, K=6), 32)(before).exp()
    assert p.shape == (1, 6) and (p.diff(dim=1) >= 0).all() and 0 < p.min() and p.max() < 1


def test_sigreg_punishes_states_that_are_all_the_same():
    torch = pytest.importorskip("torch")
    from lortrace.benchmark.jepa import sigreg

    torch.manual_seed(0)
    assert sigreg(torch.randn(512, 16)) < sigreg(torch.zeros(512, 16)) / 20


def test_prediction_hours_stay_inside_their_period():
    pytest.importorskip("torch")
    module = script("jepa")
    year = np.repeat([2020, 2021, 2022], 400)
    spots = module.positions({"year": year}, 48, "val")
    assert year[spots["check"] + 1].min() == 2021 and year[spots["all"] + module.K].max() == 2021
    assert year[spots["fit"] + module.K].max() == 2020 and spots["fit"][0] == 47
    assert spots["next_hour"][0] == 799 and spots["next_hour"][-1] == 1198  # every hour of 2022, once


def test_a_tiny_jepa_learns_an_event_with_a_warning_sign():
    torch = pytest.importorskip("torch")
    from lortrace.benchmark import jepa

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    event = rng.random(1500) < 0.05
    tokens = torch.tensor(np.c_[np.roll(event, -1), rng.normal(size=1500)], dtype=torch.float32)
    y = torch.tensor(jepa.event_within(event, 2), dtype=torch.float32)
    encoder, predictor, history = jepa.pretrain(tokens, 0, 1400, 8, 2, 1, 128, seed=0)
    assert np.isfinite(history).all()
    t = torch.arange(7, 1400)
    h = jepa.states(encoder, tokens, t, 8)
    head = jepa.Head(predictor)
    jepa.fit_events(h, y[t], head, list(head.parameters()), 8, 64, 1e-3)
    with torch.no_grad():
        p = 1 - head(h).exp()
    assert p[y[t, 0] == 1, 0].median() > p[y[t, 0] == 0, 0].median() + 0.3


def test_every_value_token_gets_the_cell_of_its_feature_and_step():
    # Two steps of two features in the order (1, 0), then two window fields; 0 in the mask is a name.
    mask = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 1, 0, 1, 1, 0, 1])
    cols = np.array([-1, 1, 1, -1, 0, -1, 1, -1, 0, 0, -1, -1, -1, -1, -1])
    cells = script("learn_lor").cell_numbers(mask, cols, n_features=2, steps=2)
    assert cells.tolist() == [-1, 2, 2, -1, 0, -1, 3, -1, 1, 1, -1, 4, 4, -1, 5]


def test_window_features_end_with_the_clock():
    data = {"X": np.zeros((2, 12, 8)), "Wf": np.array([[6, 2, 3, 0], [18, 4, 12, 1]])}
    assert np.array_equal(sv.window_features(data)[:, -5:], sv.clock_features(data))
