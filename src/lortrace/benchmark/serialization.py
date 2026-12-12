"""Serialize numeric time-series windows into text / tokens for the LLM.

Tabular LLM anomaly methods (e.g. AnoLLM) convert a row into ``"col is val, col2 is val2, ..."`` and
fine-tunes an LLM with next-token prediction. We adapt this to time series: a
window of ``W`` timesteps is serialized in chronological order, with each
per-step feature named ``t{step}_{feature}``. Window-level context features
(calendar, battery availability) are emitted once, first.

When ``descriptions`` are provided, a compact ``Schema: ...`` block is
prepended once per window (identical at train and score). Schema tokens are
never included in the value-token NLL mask.

Two representations are produced from the same scheme:

* :meth:`Serializer.to_text` - a plain string used for training via TRL's
  ``SFTTrainer`` (loss over the whole sequence).
* :meth:`Serializer.to_tokens` - token ids plus a boolean value-mask used for
  scoring, so negative log-likelihood is summed over *feature-value* tokens
  only (never the column names, schema, or separators). It tokenizes the same
  string as :meth:`Serializer.to_text` in one call, so scoring sees exactly the
  token ids the model was trained on.

Feature order is permuted *within* each timestep to discourage the model from
relying on position (as in AnoLLM-style tabular serialization). The chronological order of timesteps is
preserved.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

UNKNOWN_TOKEN = "Unknown"


def resolve_text_tokenizer(tokenizer_or_processor):
    """Return an object with HuggingFace ``encode`` / special-token ids.

    Vision-language checkpoints (e.g. Cosmos Reason / Qwen2.5-VL) load a
    ``Processor`` that wraps a text tokenizer. Scoring and value masking need
    the inner tokenizer's ``encode`` API.
    """
    tok = tokenizer_or_processor
    if tok is None:
        raise TypeError("tokenizer is None")
    if callable(getattr(tok, "encode", None)):
        return tok
    for attr in ("tokenizer", "text_tokenizer", "sp_model"):
        inner = getattr(tok, attr, None)
        if inner is not None and callable(getattr(inner, "encode", None)):
            return inner
    raise TypeError(
        f"Expected a text tokenizer with encode(), got {type(tok).__name__}. "
        "Vision-language processors must expose .tokenizer."
    )


def format_scaled_value(value: float) -> str:
    """Format a standard-rescaled numeric value to a single decimal place."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return UNKNOWN_TOKEN
    return f"{float(value):.1f}"


def format_int_value(value: float) -> str:
    """Format a window-level integer feature (calendar / flags)."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return UNKNOWN_TOKEN
    return str(int(round(float(value))))


def _as_desc_map(descriptions: Mapping[str, str] | object | None) -> dict[str, str]:
    if descriptions is None:
        return {}
    if isinstance(descriptions, dict):
        return {str(k): str(v) for k, v in descriptions.items()}
    # SimpleNamespace / Config from YAML
    if hasattr(descriptions, "__dict__"):
        return {str(k): str(v) for k, v in vars(descriptions).items()}
    raise TypeError(f"Unsupported descriptions type: {type(descriptions)!r}")


@dataclass
class Serializer:
    """Builds text/token representations of a window.

    Args:
        per_step_features: Names of the rescaled features serialized per step.
        window_features: Names of the window-level context features.
        window_size: Number of timesteps per window (``W``).
        descriptions: Optional map of feature name -> short description used to
            build a leading Schema block.
        continuous_window_features: Window-level fields serialized with one
            decimal (z-scored log-signature coeffs); others use integers.
    """

    per_step_features: Sequence[str]
    window_features: Sequence[str]
    window_size: int
    descriptions: Mapping[str, str] | None = None
    continuous_window_features: Sequence[str] = ()
    _desc_map: dict[str, str] = field(init=False, repr=False, default_factory=dict)
    _continuous_window: set[str] = field(init=False, repr=False, default_factory=set)

    def __post_init__(self) -> None:
        self._desc_map = _as_desc_map(self.descriptions)
        self._continuous_window = {
            str(n) for n in self.continuous_window_features
        } | {str(n) for n in self.window_features if str(n).startswith("logsig_")}

    def default_permutation(self) -> list[int]:
        return list(range(len(self.per_step_features)))

    def random_permutation(self, rng: np.random.Generator) -> list[int]:
        perm = self.default_permutation()
        rng.shuffle(perm)
        return perm

    def schema_text(self) -> str:
        """Compact schema header prepended to every window (or empty)."""
        if not self._desc_map:
            return ""
        parts: list[str] = []
        for name in list(self.window_features) + list(self.per_step_features):
            desc = self._desc_map.get(name)
            if desc:
                parts.append(f"{name}={desc}")
        if not parts:
            return ""
        return (
            "Schema: "
            + "; ".join(parts)
            + ". Per-step values are train-split z-scores; "
            "logsig_* are train z-scored log-signature coeffs; "
            "other window fields are raw integers. "
        )

    def _segments(
        self,
        x_window: np.ndarray,
        window_row: np.ndarray,
        perm: Sequence[int],
    ) -> list[tuple[str, str]]:
        """Return ``(prefix, value)`` segments for a single window.

        ``prefix`` is ``" {name} is "`` and ``value`` is the formatted number.
        """
        if x_window.shape[0] != self.window_size:
            raise ValueError(
                f"Expected window of {self.window_size} steps, got {x_window.shape[0]}"
            )
        expected_f = len(self.per_step_features)
        if x_window.shape[1] != expected_f:
            raise ValueError(
                f"Expected {expected_f} per-step features, got {x_window.shape[1]}"
            )
        if len(window_row) != len(self.window_features):
            raise ValueError(
                f"Expected {len(self.window_features)} window features, "
                f"got {len(window_row)}"
            )

        segments: list[tuple[str, str]] = []
        for name, value in zip(self.window_features, window_row):
            if name in self._continuous_window:
                fmt = format_scaled_value(value)
            else:
                fmt = format_int_value(value)
            segments.append((f" {name} is ", fmt))

        for step in range(self.window_size):
            for j in perm:
                name = f"t{step}_{self.per_step_features[j]}"
                segments.append((f" {name} is ", format_scaled_value(x_window[step, j])))
        return segments

    def _text_with_value_spans(
        self,
        x_window: np.ndarray,
        window_row: np.ndarray,
        perm: Sequence[int],
        eos_token: str,
    ) -> tuple[str, list[tuple[int, int, int]]]:
        """Build the serialized string and the character span of every value.

        Returns ``(text, spans)`` where each span is ``(start, end, feature_idx)``
        over ``text``; ``feature_idx`` is the per-step feature index, or -1 for
        window-level values. This is the single source of the serialized text
        for both training (:meth:`to_text`) and scoring (:meth:`to_tokens`).

        Each span starts at the space before the value (the last character of
        ``" name is "``). Tokenizers fold that space into the token that chooses
        the sign: ``" "`` before a positive value, ``" -"`` before a negative
        one (``"▁"`` / ``"▁-"`` in SentencePiece). Including it means the sign
        choice is scored for every value, not only for negative ones.
        """
        segments = self._segments(x_window, window_row, perm)
        n_window_level = len(self.window_features)
        parts: list[str] = [self.schema_text()]
        pos = len(parts[0])
        spans: list[tuple[int, int, int]] = []
        for seg_idx, (prefix, value) in enumerate(segments):
            if seg_idx > 0:
                parts.append(",")
                pos += 1
            parts.append(prefix)
            pos += len(prefix)
            if seg_idx < n_window_level or not perm:
                feature_idx = -1
            else:
                feature_idx = int(perm[(seg_idx - n_window_level) % len(perm)])
            # prefix is " {name} is ", so text[pos - 1] is the space before the value.
            spans.append((pos - 1, pos + len(value), feature_idx))
            parts.append(value + " ")
            pos += len(value) + 1
        parts.append(eos_token)
        return "".join(parts), spans

    def to_text(
        self,
        x_window: np.ndarray,
        window_row: np.ndarray,
        perm: Sequence[int],
        eos_token: str,
    ) -> str:
        """Serialize a window to a training string terminated by ``eos_token``.

        Format: ``schema + " name is value , name is value ... " + eos_token``.
        """
        text, _ = self._text_with_value_spans(x_window, window_row, perm, eos_token)
        return text

    def to_tokens(
        self,
        x_window: np.ndarray,
        window_row: np.ndarray,
        perm: Sequence[int],
        tokenizer,
    ) -> dict[str, list[int]]:
        """Tokenize a window exactly as training does, with a per-token value mask.

        The whole :meth:`to_text` string is tokenized in one call with the same
        special-token rule as training (see :func:`training_add_special_tokens`),
        so scored token ids are identical to the ids the model was fine-tuned on.
        Value tokens are then located by character offsets: a token is a value
        token if it overlaps a value's span, which starts at the space before the
        value. The sign-choice token (``" "`` for positive, ``" -"`` for negative)
        is therefore scored for every value, whatever its sign.

        Returns a dict with:
            input_ids:   list[int]
            value_mask:  list[int]  (1 where the token overlaps a feature value)
            col_ids:     list[int]  (per-step feature index for value tokens, else -1;
                                     window-level values use -1)
        Schema, names, separators and special tokens are never value tokens.
        """
        tokenizer = resolve_text_tokenizer(tokenizer)
        eos_token = getattr(tokenizer, "eos_token", None) or ""
        text, spans = self._text_with_value_spans(x_window, window_row, perm, eos_token)
        try:
            enc = tokenizer(
                text,
                add_special_tokens=training_add_special_tokens(tokenizer, text),
                return_offsets_mapping=True,
            )
        except NotImplementedError as exc:  # slow (Python) tokenizers have no offsets
            raise TypeError(
                "Scoring needs a fast tokenizer (return_offsets_mapping); "
                f"got {type(tokenizer).__name__}."
            ) from exc
        input_ids = list(enc["input_ids"])
        offsets = enc["offset_mapping"]

        value_mask = [0] * len(input_ids)
        col_ids = [-1] * len(input_ids)
        span_idx = 0
        for t, (start, end) in enumerate(offsets):
            if end <= start:  # special / zero-width tokens
                continue
            # Spans and offsets are both increasing; skip spans ending before this token.
            while span_idx < len(spans) and spans[span_idx][1] <= start:
                span_idx += 1
            if span_idx < len(spans) and spans[span_idx][0] < end:
                value_mask[t] = 1
                col_ids[t] = spans[span_idx][2]
        return {"input_ids": input_ids, "value_mask": value_mask, "col_ids": col_ids}


# Bumped whenever the scored token sequence changes, so stale score checkpoints
# are never resumed or mixed with new ones.
#   1: value/prefix/separator pieces tokenized separately (did not match training).
#   2: whole training string tokenized once; values located by character offsets
#      (sign-choice token scored for negative values only).
#   3: value spans include the preceding space, so the sign-choice token is
#      scored for positive and negative values alike.
SERIALIZATION_VERSION = 3


def training_add_special_tokens(tokenizer, text: str) -> bool:
    """Return the ``add_special_tokens`` value the SFT trainer used for ``text``.

    Mirrors Unsloth's ``SFTTrainer._prepare_dataset`` (Unsloth 2026.11.4): special
    tokens are added unless the text already starts with the BOS token, or the
    BOS token appears in the tokenizer's chat template (double-BOS guard).
    """
    bos = getattr(tokenizer, "bos_token", None)
    if bos is None:
        return True
    template = getattr(tokenizer, "chat_template", None) or ""
    if not isinstance(template, str):
        template = str(template)
    return not (text.startswith(bos) or bos in template)


def serializer_from_manifest(manifest: dict) -> Serializer:
    """Build a :class:`Serializer` from a preprocessing ``manifest.json`` dict."""
    return Serializer(
        per_step_features=manifest["per_step_features"],
        window_features=manifest["window_features"],
        window_size=manifest["window_size"],
        descriptions=manifest.get("descriptions"),
        continuous_window_features=manifest.get("continuous_window_features") or (),
    )
