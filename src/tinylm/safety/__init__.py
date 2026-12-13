"""Safety layer for borrowed boards (docs/safety.md, rules S1-S12)."""

from __future__ import annotations

from .audit import AuditLog
from .identity import verify as verify_identity
from .lint import LintIssue, lint_firmware
from .preflight import PreflightResult, run_preflight
from .redact import redact_identifier
from .uploads import UploadCounter, UploadLimitError

__all__ = [
    "AuditLog",
    "LintIssue",
    "PreflightResult",
    "UploadCounter",
    "UploadLimitError",
    "lint_firmware",
    "redact_identifier",
    "run_preflight",
    "verify_identity",
]
