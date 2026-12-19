"""Training-free JEV readout: ask an instruct model whether an hour is a Lack of Reserve.

LLM-as-Jev (Li & Wagle, 2026) reads a decision from a chat model without generating text:
the prompt lists numbered options, the assistant turn is prefilled with ``Best answer: [``,
and option k is scored by the log-probability of the completion ``k]``. A softmax over the
options gives their probabilities. Here the options are "no lack of reserve" and "lack of
reserve"; both orders are asked and averaged, so the order of the options cannot decide.

Unlike the LORTrace likelihood, the window is written in real units (MW, $/MWh, degrees C),
because z-scores mean nothing to a model that has not been fine-tuned on them. The date is
left out (only hour, weekday and month, as in LORTrace), so the model cannot recall events
it may have read about, such as June 2022.

This module only builds text and combines probabilities (CPU); scripts/jev.py runs models.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np

LABELS = {
    "RRP": ("price", "$/MWh", 0),
    "TOTALDEMAND": ("demand", "MW", 0),
    "TEMPERATURE": ("temperature", "C", 1),
    "AVAILABLEGENERATION": ("available generation", "MW", 0),
    "NETINTERCHANGE": ("net interchange, export positive", "MW", 0),
    "TOTALINTERMITTENTGENERATION": ("wind and solar output", "MW", 0),
    "reserve_margin": ("available generation minus demand", "MW", 0),
    "curtailment_gap": ("wind and solar available but not dispatched", "MW", 0),
}
OPTIONS = ("No lack of reserve", "Lack of reserve (LOR)")
ORDERS = ((0, 1), (1, 0))  # option shown as [1] and [2]
LOR = 1
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")
DEFINITION = (
    "In the Australian National Electricity Market, AEMO declares a Lack of Reserve (LOR) "
    "when the spare generation capacity in a region falls below the reserve it requires."
)
PREFILL = "Best answer: ["


def real_units(x_window: np.ndarray, names: list[str], scaling: dict[str, list[float]]) -> np.ndarray:
    """Undo the training-set z-scoring: one row per 5-minute step, one column per feature."""
    mean = np.array([scaling[n][0] for n in names])
    std = np.array([scaling[n][1] for n in names])
    return np.asarray(x_window, dtype=np.float64) * std + mean


def state_text(values: np.ndarray, names: list[str], window_row: np.ndarray, window_names: list[str]) -> str:
    """The hour as plain text: when it is, then each feature's twelve 5-minute values."""
    w = dict(zip(window_names, np.asarray(window_row).tolist()))
    hour = int(w["hour"])
    when = (f"New South Wales, the hour ending {hour:02d}:00 on a {DAYS[int(w['dayofweek'])]} "
            f"in {MONTHS[int(w['month']) - 1]}. Values every 5 minutes, oldest first.")
    lines = [when]
    for j, name in enumerate(names):
        label, unit, decimals = LABELS.get(name, (name, "", 1))
        numbers = ", ".join(f"{round(v, decimals) + 0.0:.{decimals}f}" for v in values[:, j])  # no "-0"
        lines.append(f"- {label} ({unit}): {numbers}")
    if "battery_active" in w:
        lines.append(f"- a large battery was {'active' if w['battery_active'] else 'not active'}")
    return "\n".join(lines)


def prompt(state: str, order: tuple[int, int]) -> str:
    """The user message of LLM-as-Jev, with the LOR definition before the state."""
    options = "\n".join(f"[{k + 1}] {OPTIONS[o]}" for k, o in enumerate(order))
    return (f"{DEFINITION}\n\nState:\n{state}\n\nIs this hour a Lack of Reserve?\n"
            f"Options:\n{options}\nSelect one option. Answer only with its bracketed numeric identifier.")


def lor_probability(logp: np.ndarray) -> np.ndarray:
    """P(LOR) from log-probabilities of shape (windows, orders, shown options), averaged over orders.

    ``logp[:, i, k]`` is the log-probability of answering ``[k+1]`` when the options are shown
    in ``ORDERS[i]``. The softmax runs over the options of one order, as in Eq. (1) of the paper.
    """
    logp = np.asarray(logp, dtype=np.float64)
    p = np.exp(logp - logp.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    lor_slot = np.array([order.index(LOR) for order in ORDERS])
    return p[:, np.arange(len(ORDERS)), lor_slot].mean(axis=1)


def hour_ending(ts: int) -> str:
    """For logs only: the window's end time, market clock (the model never sees the date)."""
    return datetime.fromtimestamp(ts / 1e9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M")
