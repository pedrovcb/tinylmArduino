"""Safety layer for borrowed boards (docs/safety.md, rules S1-S12)."""

from __future__ import annotations

from .audit import AuditLog
from .identity import verify as verify_identity
from .lint import LintIssue, lint_firmware
from .preflight import PreflightResult, run_preflight
from .redact import redact_identifier
from .restore import BackupOutcome, RestoreManager
from .session import RunInProgress, RunSession
from .uploads import UploadCounter, UploadLimitError

__all__ = [
    "AuditLog",
    "BackupOutcome",
    "LintIssue",
    "PreflightResult",
    "RestoreManager",
    "RunInProgress",
    "RunSession",
    "UploadCounter",
    "UploadLimitError",
    "lint_firmware",
    "redact_identifier",
    "run_preflight",
    "verify_identity",
]
