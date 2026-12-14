"""Tests for the baselines and the follow-up experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lortrace.benchmark import baselines as bl
from lortrace.benchmark import config as cfg_mod
from lortrace.benchmark import preprocessing as pp
from lortrace.benchmark import training as tr
from synthetic import build_environment

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import experiments as ex  # noqa: E402


def test_alarm_metrics():
    positive = np.array([1, 0, 1, 0, 0], bool)
    m = bl.alarm_metrics(bl.flag_top(np.array([5.0, 4, 1, 0, 0]), 2), positive)
    assert (m["alarms"], m["hits"], m["precision"], m["recall"], m["f1"]) == (2, 1, 0.5, 0.5, 0.5)


def test_lowest_surplus_ranks_the_tightest_window_first():
    x = np.zeros((2, 3, 2))
    x[1, 2, 1] = -4
    assert bl.lowest_surplus({"X": x}, ["RRP", "reserve_margin"]).argmax() == 1


def test_no_lor_run_swaps_only_the_excluded_windows(tmp_path):
    cfg = cfg_mod.load_config(build_environment(tmp_path))
    pp.run_preprocessing(cfg)
    split = pp.load_split(cfg, "train")
    cfg.training.max_train_windows = len(split["X"]) // 2
    split["train_normal"] = np.arange(len(split["X"])) % 5 != 0
    cfg.training.setting = "unsupervised"
    before = tr._select_training_windows(cfg, split)
    cfg.training.setting, cfg.training.keep_unsupervised_sample = "semi_supervised", True
    after = tr._select_training_windows(cfg, split)
    kept = split["train_normal"][before]
    assert np.array_equal(before[kept], after[kept])
    assert split["train_normal"][after].all()
    assert len(set(after)) == len(before) and (~kept).any()


@pytest.mark.parametrize("model", ex.MODELS)
def test_experiment_configs_change_only_what_they_should(model):
    control = ex.build_config("control", model)
    for name in ex.EXPERIMENTS:
        cfg = ex.build_config(name, model)
        assert cfg["artifacts"]["scores_dir"] == f"outputs/experiments/{name}/{model}/scores"
        if name != "features":
            assert cfg["artifacts"]["model_dir"].startswith(f"outputs/experiments/{name}/")
        for key in set(control) - {"artifacts"}:
            changed = {"no-gap": "features", "no-lor": "training"}.get(name)
            assert (cfg[key] != control[key]) == (key == changed), (name, key)


def test_report_uses_the_current_labels_not_the_saved_ones(tmp_path, monkeypatch):
    model, out = "SmolLM2-360M", tmp_path / "tables"
    end_ts, scores = np.arange(1, 7), np.array([6.0, 5, 4, 3, 2, 1])
    current, saved, forecast = np.array([1, 1, 0, 0, 0, 0]), np.array([0, 0, 0, 0, 1, 1]), np.array([1, 0, 0, 0, 0, 1])
    released, run = tmp_path / "results" / model, tmp_path / ex.OUT / "control" / model / "scores"
    released.mkdir(parents=True)
    run.mkdir(parents=True)
    order = np.array([3, 0, 5, 1, 4, 2])  # rows are matched on time, not on position
    np.savez(released / "val_test_scores.npz", end_ts=end_ts[order], actual_sev=current[order],
             forecast_sev=forecast[order])
    np.savez(run / "val_scores.npz", end_ts=end_ts, scores=scores, actual_sev=saved, forecast_sev=forecast)
    monkeypatch.setattr(ex, "ROOT", tmp_path)
    ex.report(["control", "longer"], [model], "val", str(out))
    table = pd.read_csv(out / "summary_val.csv")
    assert len(table) == 1
    assert (table.roc_auc[0], table.lor_hours[0], table.hits[0]) == (1.0, 2, 2)
