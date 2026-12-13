"""Privacy helpers: identifiers never leave the machine in clear text (S11)."""

from __future__ import annotations

import hashlib


def redact_identifier(value: str | None, keep: int = 4, prefix: int = 8) -> str | None:
    """Hash the identifier and keep only a short prefix plus its last characters."""
    if not value:
        return None
    cleaned = value.strip()
    if len(cleaned) <= keep:
        return "*" * len(cleaned)
    digest = hashlib.sha256(cleaned.encode("utf-8")).hexdigest()[:prefix]
    return f"{digest}...{cleaned[-keep:]}"
