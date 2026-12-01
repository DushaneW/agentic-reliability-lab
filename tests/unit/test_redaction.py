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
