from __future__ import annotations

import sys
from typing import Any

from rich.console import Console


def safe_console_print(console: Console, *objects: object, **kwargs: Any) -> None:
    """Print diagnostics without allowing presentation failures to alter gate status."""
    try:
        console.print(*objects, **kwargs)
    except Exception as exc:
        fallback = sys.__stderr__
        if fallback is None:
            return
        try:
            fallback.write(
                f"DataPulse CLI output failed ({type(exc).__name__}): {exc}\n"
            )
            fallback.flush()
        except Exception:
            # No writable diagnostic stream remains; keep the command's exit contract.
            pass
