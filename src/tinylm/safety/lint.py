"""Static lint of the firmware sources: no EEPROM/NVS, no unauthorized pins."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from ..config import load_yaml
from ..paths import CONFIG, ROOT


@dataclass
class LintIssue:
    path: str
    line: int
    reason: str
    text: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.reason}: {self.text.strip()}"


def lint_firmware(root: str | Path | None = None, rules: dict | None = None) -> list[LintIssue]:
    root = Path(root) if root else ROOT
    rules = rules or load_yaml(CONFIG / "safety.yaml")["firmware_lint"]
    forbidden = [re.compile(pattern) for pattern in rules["forbidden_patterns"]]
    pin_apis = [re.compile(pattern) for pattern in rules["pin_api_patterns"]]
    allowed_token = rules["pin_api_allowlist_token"]
    issues: list[LintIssue] = []
    seen: set[Path] = set()
    for pattern in rules["scanned_globs"]:
        for path in root.glob(pattern):
            if path in seen or not path.is_file():
                continue
            seen.add(path)
            # Generated model headers are pure data and are not scanned.
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                for regex in forbidden:
                    if regex.search(line):
                        issues.append(
                            LintIssue(
                                str(path.relative_to(root)),
                                number,
                                f"forbidden API /{regex.pattern}/",
                                line,
                            )
                        )
                if allowed_token not in line:
                    for regex in pin_apis:
                        if regex.search(line):
                            issues.append(
                                LintIssue(
                                    str(path.relative_to(root)),
                                    number,
                                    f"pin API outside the allowlist ({allowed_token})",
                                    line,
                                )
                            )
    return issues
