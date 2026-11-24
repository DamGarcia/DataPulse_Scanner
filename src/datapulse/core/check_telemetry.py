"""JSON coercion, diagnostic sanitization, and lifecycle metric assembly helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from pydantic import JsonValue

from datapulse.core.check_exceptions import CheckError

DIAGNOSTIC_KEYS: frozenset[str] = frozenset(
    {
        "failed_stage",
        "exception_type",
        "error_message",
        "error_details",
        "failure_summary",
    }
)
RESERVED_METRIC_KEYS: frozenset[str] = frozenset({"stage_timings_ms", *DIAGNOSTIC_KEYS})
MAX_DIAGNOSTIC_STR_LEN: int = 2000
_SENSITIVE_PATTERN = re.compile(
    r"(?i)(password|passwd|secret|token|api[_-]?key|authorization)\s*[:=]\s*[^\s,;\"']+"
)


def sanitize_text(text: str, *, max_len: int = MAX_DIAGNOSTIC_STR_LEN) -> str:
    """Redact sensitive key/value patterns and bound diagnostic string length."""
    redacted = _SENSITIVE_PATTERN.sub(r"\1=[REDACTED]", text)
    if len(redacted) > max_len:
        return f"{redacted[:max_len]}...[truncated]"
    return redacted


def to_json_value(
    value: Any,
    *,
    _seen: frozenset[int] = frozenset(),
) -> JsonValue:
    """Recursively coerce arbitrary values into valid Pydantic JsonValue instances."""
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        return sanitize_text(value.decode("utf-8", errors="replace"))

    obj_id = id(value)
    if isinstance(value, (Mapping, list, tuple, set, frozenset)):
        if obj_id in _seen:
            return "[REDACTED_CYCLE]"
        next_seen = _seen | {obj_id}

        if isinstance(value, Mapping):
            return {
                sanitize_text(str(k), max_len=256): to_json_value(v, _seen=next_seen)
                for k, v in value.items()
            }
        if isinstance(value, (set, frozenset)):
            items = [to_json_value(item, _seen=next_seen) for item in value]
            return sorted(
                items,
                key=lambda x: (x is None, str(type(x).__name__), str(x)),
            )
        return [to_json_value(item, _seen=next_seen) for item in value]

    return sanitize_text(str(value))


def build_error_diagnostics(
    exc: Exception,
    *,
    stage: str,
    summary_metrics: dict[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    """Build structured, sanitized failure diagnostics from an exception."""
    diagnostics: dict[str, JsonValue] = {
        "failed_stage": stage,
        "exception_type": type(exc).__name__,
        "error_message": sanitize_text(str(exc)),
    }

    if isinstance(exc, CheckError) and exc.details:
        sanitized_details = {
            sanitize_text(str(k), max_len=256): to_json_value(v)
            for k, v in exc.details.items()
        }
        if summary_metrics:
            for key, val in summary_metrics.items():
                if key in sanitized_details and sanitized_details[key] is None:
                    sanitized_details[key] = val
        diagnostics["error_details"] = sanitized_details
    elif summary_metrics:
        diagnostics["failure_summary"] = dict(summary_metrics)

    return diagnostics


def assemble_metrics(
    *,
    summary_metrics: Mapping[str, Any] | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    stage_timings_ms: Mapping[str, int],
) -> dict[str, JsonValue]:
    """Assemble metrics in priority order: summary -> error diagnostics -> stage timings."""
    assembled: dict[str, JsonValue] = {}

    if summary_metrics:
        for key, val in summary_metrics.items():
            key_str = str(key)
            if key_str not in RESERVED_METRIC_KEYS:
                assembled[key_str] = to_json_value(val)

    if diagnostics:
        for key, val in diagnostics.items():
            key_str = str(key)
            if key_str in DIAGNOSTIC_KEYS:
                assembled[key_str] = to_json_value(val)

    assembled["stage_timings_ms"] = {
        str(stage): int(ms) for stage, ms in stage_timings_ms.items()
    }
    return assembled
