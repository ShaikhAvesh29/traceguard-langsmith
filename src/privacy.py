from __future__ import annotations

import re
from typing import Any

PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}"), "[REDACTED_EMAIL]"),
    (re.compile(r"\b(?:sk|lsv2_pt|ghp)_[A-Za-z0-9_\-]{8,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bsk-[A-Za-z0-9]{12,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?(?:\d{10}|\d{3}[\s-]\d{3}[\s-]\d{4})\b"), "[REDACTED_PHONE]"),
]


def redact_text(text: str) -> str:
    """Scrub emails, phone numbers, and secret keys from free text."""
    cleaned = text
    for pattern, replacement in PATTERNS:
        cleaned = pattern.sub(replacement, cleaned)
    return cleaned


def scrub_payload(payload: Any) -> Any:
    """Recursively sanitize nested dicts/lists before logging traces to LangSmith."""
    if isinstance(payload, str):
        return redact_text(payload)
    if isinstance(payload, dict):
        return {k: scrub_payload(v) for k, v in payload.items()}
    if isinstance(payload, list):
        return [scrub_payload(item) for item in payload]
    return payload


def contains_pii(text: str) -> bool:
    """Check whether any unredacted PII or secret pattern remains in text."""
    return any(pattern.search(text) for pattern, _ in PATTERNS)
