from __future__ import annotations

from arl.telemetry.redaction import REDACTED, redact


def test_redacts_openai_style_key() -> None:
    assert redact("key sk-abcdefghijklmnopqrstuv end") == f"key {REDACTED} end"
