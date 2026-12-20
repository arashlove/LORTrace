import importlib.util
import re
from pathlib import Path

import numpy as np
import pytest

from lortrace.benchmark import jev

NAMES = ["RRP", "TOTALDEMAND", "reserve_margin"]
SCALING = {"RRP": [70.0, 250.0], "TOTALDEMAND": [7900.0, 1260.0], "reserve_margin": [3800.0, 900.0]}
WINDOW_NAMES = ["hour", "dayofweek", "month", "battery_active"]


def test_real_units_undo_the_z_scores():
    z = np.array([[0.0, 1.0, -2.0], [1.0, 0.0, 0.5]])
    v = jev.real_units(z, NAMES, SCALING)
    assert v[0].tolist() == pytest.approx([70.0, 9160.0, 2000.0])
    assert v[1].tolist() == pytest.approx([320.0, 7900.0, 4250.0])


def test_state_gives_time_of_day_but_no_date():
    values = np.tile([300.0, 9500.4, 150.0], (12, 1))
    values[0, 2] = -0.3  # rounds to 0, not "-0"
    text = jev.state_text(values, NAMES, np.array([18, 1, 6, 0]), WINDOW_NAMES)
    assert "hour ending 18:00 on a Tuesday in June" in text
    assert not re.search(r"\b(19|20)\d\d\b", text)  # no year anywhere
    assert "- available generation minus demand (MW): 0, 150, 150" in text
    assert "- demand (MW): 9500, " in text
    assert "not active" in text


def test_prompt_lists_the_options_in_the_given_order():
    a = jev.prompt("S", (0, 1))
    b = jev.prompt("S", (1, 0))
    assert "[1] No lack of reserve\n[2] Lack of reserve (LOR)" in a
    assert "[1] Lack of reserve (LOR)\n[2] No lack of reserve" in b
    assert a.endswith("Answer only with its bracketed numeric identifier.")


def test_lor_probability_follows_the_option_not_its_position():
    lor_first_order0 = np.log([[0.2, 0.8], [0.8, 0.2]])  # LOR is [2] in order 0 and [1] in order 1
    assert jev.lor_probability(lor_first_order0[None])[0] == pytest.approx(0.8)
    always_first = np.log([[0.9, 0.1], [0.9, 0.1]])  # pure position bias cancels out
    assert jev.lor_probability(always_first[None])[0] == pytest.approx(0.5)


def test_lor_probability_normalises_over_the_options_only():
    small = np.log([[0.02, 0.06], [0.06, 0.02]])  # most mass went to other tokens
    assert jev.lor_probability(small[None])[0] == pytest.approx(0.75)


def test_a_feature_can_be_left_out_of_the_prompt():
    path = Path(__file__).resolve().parents[1] / "scripts" / "jev.py"
    spec = importlib.util.spec_from_file_location("jev_script", path)
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    names = [*NAMES, "curtailment_gap"]
    manifest = {"per_step_features": names, "scaling": {**SCALING, "curtailment_gap": [50.0, 10.0]},
                "window_features": WINDOW_NAMES}
    data = {"X": np.zeros((1, 12, 4)), "Wf": np.array([[18, 1, 6, 0]])}
    full = script.user_messages(data, manifest, 0)
    less = script.user_messages(data, manifest, 0, ["curtailment_gap"])
    for a, b in zip(full, less):
        gone = [line for line in a.splitlines() if line not in b.splitlines()]
        assert len(gone) == 1 and gone[0].startswith("- wind and solar available but not dispatched")
        assert [line for line in a.splitlines() if line not in gone] == b.splitlines()
    assert script.variant([]) == "" and script.variant(["curtailment_gap"]) == "_without_curtailment_gap"
