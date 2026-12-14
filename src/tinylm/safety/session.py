"""Run session: lockfile plus guaranteed restore on error or Ctrl-C (S10)."""

from __future__ import annotations

import atexit
import signal
from collections.abc import Callable
from pathlib import Path

from ..paths import ROOT


class RunInProgress(RuntimeError):
    pass


class RunSession:
    def __init__(self, lock_path: str | Path | None = None) -> None:
        self.lock_path = Path(lock_path) if lock_path else ROOT / "RUN_IN_PROGRESS"
        self._restore: Callable[[], None] | None = None
        self._previous: dict[int, object] = {}
        self.closed = False

    def __enter__(self) -> RunSession:
        if self.lock_path.exists():
            raise RunInProgress(
                f"{self.lock_path.name} exists: an earlier run was interrupted. "
                "Run `tinylm restore` before starting a new one."
            )
        self.lock_path.write_text("run in progress\n", encoding="utf-8")
        atexit.register(self.close)
        for sig in (signal.SIGINT, signal.SIGTERM):
            self._previous[sig] = signal.getsignal(sig)
            signal.signal(sig, self._handle)
        return self

    def on_restore(self, callback: Callable[[], None]) -> None:
        self._restore = callback

    def clear_restore(self) -> None:
        """Avoid restoring the same backup twice when the run already did it."""
        self._restore = None

    def _handle(self, signum, frame):  # pragma: no cover - signal path
        self.close()
        previous = self._previous.get(signum)
        if callable(previous):
            previous(signum, frame)
        raise SystemExit(130)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        if self._restore is not None:
            try:
                self._restore()
            except Exception as exc:  # never hide the original failure
                print(f"restore failed: {exc}")
        self.lock_path.unlink(missing_ok=True)
        atexit.unregister(self.close)

    def __exit__(self, *exc) -> None:
        self.close()
