"""Tests for deterministic serialization, permutations, and value masking."""

from __future__ import annotations

import numpy as np

from lortrace.benchmark.serialization import (
    Serializer,
    format_scaled_value,
    resolve_text_tokenizer,
    training_add_special_tokens,
)


class FakeTokenizer:
    """Char-level fast-tokenizer stand-in with offsets.

    Like byte-level BPE tokenizers (GPT-2 / Llama 3 / Qwen), it merges a space
    followed by a minus sign into one token (``" -"``), so tokenizing a value on
    its own gives different ids than tokenizing it inside the full text.
    Whitespace otherwise becomes its own token; ``<eos>`` is one special token.
    """

    bos_token = "<bos>"
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    eos_token = "<eos>"
    chat_template = None
    MERGED_MINUS_ID = 3

    def _tokenize(self, text):
        ids, offsets, i = [], [], 0
        while i < len(text):
            if text.startswith(self.eos_token, i):
                ids.append(self.eos_token_id)
                offsets.append((i, i + len(self.eos_token)))
                i += len(self.eos_token)
            elif text.startswith(" -", i):
                ids.append(self.MERGED_MINUS_ID)
                offsets.append((i, i + 2))
                i += 2
            else:
                ids.append(ord(text[i]) % 90 + 10)
                offsets.append((i, i + 1))
                i += 1
        return ids, offsets

    def __call__(self, text, add_special_tokens=True, return_offsets_mapping=False):
        ids, offsets = self._tokenize(text)
        if add_special_tokens:
            ids, offsets = [self.bos_token_id] + ids, [(0, 0)] + offsets
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return out

    def encode(self, text, add_special_tokens=False):
        return self(text, add_special_tokens=add_special_tokens)["input_ids"]


class FakeVLProcessor:
    """Mimics Qwen2.5-VL / Cosmos processor wrapping a text tokenizer."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def decode(self, *args, **kwargs):
        return ""


def test_resolve_text_tokenizer_unwraps_vl_processor():
    inner = FakeTokenizer()
    proc = FakeVLProcessor(inner)
    assert resolve_text_tokenizer(proc) is inner
    assert resolve_text_tokenizer(inner) is inner


def test_to_tokens_accepts_vl_processor():
    s = _serializer()
    tok = FakeVLProcessor(FakeTokenizer())
    x = np.zeros((3, 3), dtype=np.float32)
    wf = np.array([0, 0], dtype=np.float32)
    out = s.to_tokens(x, wf, [0, 1, 2], tok)
    assert sum(out["value_mask"]) > 0



def _serializer():
    return Serializer(
        per_step_features=["RRP", "TOTALDEMAND", "reserve_margin"],
        window_features=["hour", "battery_active"],
        window_size=3,
    )


def test_format_scaled_value():
    assert format_scaled_value(1.23) == "1.2"
    assert format_scaled_value(-0.25) == "-0.2" or format_scaled_value(-0.25) == "-0.3"
    assert format_scaled_value(float("nan")) == "Unknown"


def test_text_is_deterministic_and_terminated():
    s = _serializer()
    x = np.arange(9, dtype=np.float32).reshape(3, 3)
    wf = np.array([12, 1], dtype=np.float32)
    perm = [0, 1, 2]
    a = s.to_text(x, wf, perm, "<eos>")
    b = s.to_text(x, wf, perm, "<eos>")
    assert a == b
    assert a.endswith("<eos>")
    assert "t0_RRP is 0.0" in a
    assert "hour is 12" in a


def test_schema_block_prepended_when_descriptions_set():
    s = Serializer(
        per_step_features=["RRP", "TOTALDEMAND", "reserve_margin"],
        window_features=["hour", "battery_active"],
        window_size=3,
        descriptions={
            "RRP": "price AUD/MWh (z-scored)",
            "TOTALDEMAND": "demand MW (z-scored)",
            "reserve_margin": "margin (z-scored)",
            "hour": "hour 0-23",
            "battery_active": "battery flag",
        },
    )
    x = np.zeros((3, 3), dtype=np.float32)
    wf = np.array([12, 1], dtype=np.float32)
    text = s.to_text(x, wf, [0, 1, 2], "<eos>")
    assert text.startswith("Schema:")
    assert "RRP=price AUD/MWh (z-scored)" in text
    assert "hour=hour 0-23" in text
    assert text.index("Schema:") < text.index("hour is 12")

    tok = FakeTokenizer()
    out = s.to_tokens(x, wf, [0, 1, 2], tok)
    # Schema tokens must not contribute to value-token NLL.
    assert sum(out["value_mask"]) > 0
    # BOS + schema + body: first value tokens still exist after schema.
    assert out["value_mask"][0] == 0  # BOS
    # At least some leading tokens after BOS are schema (mask 0) before values.
    first_val = next(i for i, m in enumerate(out["value_mask"]) if m == 1)
    assert first_val > 1


def test_schema_empty_without_descriptions():
    s = _serializer()
    assert s.schema_text() == ""


def test_permutation_reorders_within_step_only():
    s = _serializer()
    x = np.arange(9, dtype=np.float32).reshape(3, 3)
    wf = np.array([12, 1], dtype=np.float32)
    text = s.to_text(x, wf, [2, 0, 1], "<eos>")
    # Window-level features always precede step features and keep their order.
    assert text.index("hour is") < text.index("battery_active is")
    assert text.index("battery_active is") < text.index("t0_")
    # Chronological order of steps preserved.
    assert text.index("t0_") < text.index("t1_") < text.index("t2_")


def test_value_mask_counts_and_col_ids():
    s = _serializer()
    tok = FakeTokenizer()
    x = np.zeros((3, 3), dtype=np.float32)
    wf = np.array([0, 0], dtype=np.float32)
    perm = [0, 1, 2]
    out = s.to_tokens(x, wf, perm, tok)

    input_ids = out["input_ids"]
    value_mask = out["value_mask"]
    col_ids = out["col_ids"]
    assert len(input_ids) == len(value_mask) == len(col_ids)
    assert input_ids[0] == tok.bos_token_id
    assert input_ids[-1] == tok.eos_token_id

    # Every value token is masked; value tokens for step features carry a
    # per-step feature index in [0, 2]; window-level values carry -1.
    for tok_id, is_val, col in zip(input_ids, value_mask, col_ids):
        if is_val:
            assert col in (-1, 0, 1, 2)
    assert sum(value_mask) > 0
    # At least one per-step feature index appears among value tokens.
    assert any(c in (0, 1, 2) for c in col_ids)


def test_col_ids_follow_permutation():
    s = _serializer()
    tok = FakeTokenizer()
    x = np.array([[10.0, 20.0, 30.0]], dtype=np.float32).repeat(3, axis=0)
    wf = np.array([0, 0], dtype=np.float32)
    perm = [2, 0, 1]
    out = s.to_tokens(x, wf, perm, tok)
    # The first per-step value token (after window-level block) should map to
    # feature index perm[0] == 2.
    step_feature_cols = [c for c in out["col_ids"] if c in (0, 1, 2)]
    assert step_feature_cols[0] == 2


def _mixed_sign_window():
    x = np.array([[-0.1, 1.2, 0.0], [0.3, -2.4, 5.0], [-1.0, 0.5, -0.7]], dtype=np.float32)
    wf = np.array([14, 1], dtype=np.float32)
    return x, wf


def test_scoring_tokens_match_training_tokens():
    """Scored ids must be exactly the ids the SFT trainer produced from to_text."""
    s = _serializer()
    tok = FakeTokenizer()
    x, wf = _mixed_sign_window()
    perm = [2, 0, 1]
    text = s.to_text(x, wf, perm, tok.eos_token)
    trained = tok(text, add_special_tokens=training_add_special_tokens(tok, text))["input_ids"]
    assert s.to_tokens(x, wf, perm, tok)["input_ids"] == trained


def test_value_tokens_cover_exactly_the_values():
    s = _serializer()
    tok = FakeTokenizer()
    x, wf = _mixed_sign_window()
    perm = [0, 1, 2]
    out = s.to_tokens(x, wf, perm, tok)
    text = s.to_text(x, wf, perm, tok.eos_token)
    ids, offsets = tok._tokenize(text)
    offsets = [(0, 0)] + offsets  # BOS
    value_text = "".join(
        text[a:b] for (a, b), m in zip(offsets, out["value_mask"]) if m
    )
    # Every value includes the space before it: the sign-choice token is " "
    # (positive) or the merged " -" (negative).
    expected = [" " + str(int(v)) for v in wf]
    for step in range(3):
        for j in perm:
            expected.append(" " + format_scaled_value(x[step, j]))
    assert value_text == "".join(expected)


def test_sign_choice_token_is_scored_for_every_value():
    """The token that decides the sign must count for positive and negative values."""
    s = _serializer()
    tok = FakeTokenizer()
    x, wf = _mixed_sign_window()
    perm = [0, 1, 2]
    out = s.to_tokens(x, wf, perm, tok)
    text = s.to_text(x, wf, perm, tok.eos_token)
    _, offsets = tok._tokenize(text)
    offsets = [(0, 0)] + offsets  # BOS
    _, spans = s._text_with_value_spans(x, wf, perm, tok.eos_token)
    for start, _end, _col in spans:
        # The token starting at the value's leading space is " " or " -".
        t = next(i for i, (a, _b) in enumerate(offsets) if a == start)
        assert text[offsets[t][0]:offsets[t][1]] in (" ", " -")
        assert out["value_mask"][t] == 1


def test_merged_sign_token_is_a_value_token():
    s = _serializer()
    tok = FakeTokenizer()
    x, wf = _mixed_sign_window()
    out = s.to_tokens(x, wf, [0, 1, 2], tok)
    n_negative = int((np.round(x, 1) < 0).sum())
    sign_tokens = [
        (m, c) for t, m, c in zip(out["input_ids"], out["value_mask"], out["col_ids"])
        if t == FakeTokenizer.MERGED_MINUS_ID
    ]
    assert len(sign_tokens) == n_negative
    assert all(m == 1 and c in (0, 1, 2) for m, c in sign_tokens)


def test_col_ids_attribute_each_value_to_its_feature():
    s = _serializer()
    tok = FakeTokenizer()
    x = np.array([[1.0, 2.0, 3.0]] * 3, dtype=np.float32)
    wf = np.array([7, 0], dtype=np.float32)
    perm = [2, 0, 1]
    out = s.to_tokens(x, wf, perm, tok)
    # Each value is its leading space plus its characters: " 7" -> 2 tokens,
    # " 1.0" -> 4 tokens.
    cols = [c for m, c in zip(out["value_mask"], out["col_ids"]) if m]
    window_level = cols[:4]  # " 7", " 0"
    assert window_level == [-1] * 4
    assert cols[4:] == [f for _ in range(3) for f in perm for _ in range(4)]


def test_special_tokens_follow_training_rule():
    tok = FakeTokenizer()
    assert training_add_special_tokens(tok, "hour is 1") is True
    assert training_add_special_tokens(tok, "<bos> hour is 1") is False
    tok.chat_template = "{{ '<bos>' }}{% for m in messages %}{{ m }}{% endfor %}"
    assert training_add_special_tokens(tok, "hour is 1") is False

    s = _serializer()
    x, wf = _mixed_sign_window()
    out = s.to_tokens(x, wf, [0, 1, 2], tok)
    assert out["input_ids"][0] != tok.bos_token_id
