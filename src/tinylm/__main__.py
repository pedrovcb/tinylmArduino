"""Allow `python -m tinylm ...` (used by the Makefile)."""

from __future__ import annotations

from .cli import main

raise SystemExit(main())
