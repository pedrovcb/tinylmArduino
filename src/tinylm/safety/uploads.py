"""Persistent upload counter per board (S6: flash wear protection)."""

from __future__ import annotations

import json
from pathlib import Path

from ..paths import ROOT


class UploadLimitError(RuntimeError):
    pass


class UploadCounter:
    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path) if path else ROOT / ".tinylm" / "uploads.json"

    def _load(self) -> dict:
        if not self.path.exists():
            return {}
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {}

    def total(self, board_key: str) -> int:
        return int(self._load().get(board_key, {}).get("total", 0))

    def record(self, board_key: str, count: int = 1) -> int:
        data = self._load()
        entry = data.setdefault(board_key, {"total": 0})
        entry["total"] = int(entry.get("total", 0)) + count
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        return entry["total"]

    def check(self, board_key: str, suite: str, limit: int, allow_more: bool = False) -> None:
        if allow_more:
            return
        used = self.total(board_key)
        if used >= limit:
            raise UploadLimitError(
                f"{board_key} already has {used} uploads recorded; the {suite} limit is "
                f"{limit}. Pass --allow-more-uploads only if you accept the flash wear "
                "(docs/safety.md, rule S6)."
            )
