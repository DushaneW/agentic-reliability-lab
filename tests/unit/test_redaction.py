from __future__ import annotations

from arl.telemetry.redaction import REDACTED, redact


def test_redacts_openai_style_key() -> None:
    assert redact("key sk-abcdefghijklmnopqrstuv end") == f"key {REDACTED} end"


def test_redacts_key_value_assignments() -> None:
    assert REDACTED in redact("password=hunter2")
    assert "hunter2" not in redact("API_KEY: abc123")


def test_redacts_long_base64_blobs() -> None:
    blob = "A" * 48
    assert redact(f"data {blob}") == f"data {REDACTED}"


def test_leaves_ordinary_text_alone() -> None:
    text = "sum of 1 2 3 is 6"
    assert redact(text) == text


def test_short_sk_prefix_is_not_redacted() -> None:
    assert redact("sk-short") == "sk-short"
