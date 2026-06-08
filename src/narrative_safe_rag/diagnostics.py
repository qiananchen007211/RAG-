"""Small diagnostics helpers shared by runtime modules."""

from __future__ import annotations

import os


def debug_enabled() -> bool:
    return os.getenv("KBRAG_VERBOSE", "0") == "1"


def debug_log(message: str) -> None:
    if debug_enabled():
        print(message, flush=True)
