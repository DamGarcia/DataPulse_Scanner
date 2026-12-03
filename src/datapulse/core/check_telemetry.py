"""JSON coercion, diagnostic sanitization, and lifecycle metric assembly helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

from pydantic import JsonValue

from datapulse.core.check_exceptions import (
    CheckError,
    CheckExecutionError,
    CheckResultError,
    CheckTimeoutError,
)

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
    if max_len < 1:
        raise CheckResultError(
            "max_len for diagnostic text sanitization must be at least 1.",
            details={"max_len": max_len},
        )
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
    if value is None or isinstance(value, (bool, str, int)):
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
    if not isinstance(exc, Exception):
        raise CheckResultError(
            f"Expected an Exception instance for diagnostics, got {type(exc).__name__}.",
            details={"stage": stage, "received_type": type(exc).__name__},
        )

    raw_message = exc.message if isinstance(exc, CheckError) else str(exc)
    diagnostics: dict[str, JsonValue] = {
        "failed_stage": sanitize_text(stage, max_len=256),
        "exception_type": type(exc).__name__,
        "error_message": sanitize_text(raw_message),
        "is_timeout": isinstance(exc, CheckTimeoutError),
        "is_execution_error": isinstance(exc, CheckExecutionError),
    }

    if isinstance(exc, CheckError) and exc.details:
        sanitized_details: dict[str, JsonValue] = {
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
    for label, arg in (
        ("summary_metrics", summary_metrics),
        ("diagnostics", diagnostics),
    ):
        if arg is not None and not isinstance(arg, Mapping):
            raise CheckResultError(
                f"{label} must be a Mapping or None, got {type(arg).__name__}.",
                details={"received_type": type(arg).__name__},
            )
    if not isinstance(stage_timings_ms, Mapping):
        raise CheckResultError(
            f"stage_timings_ms must be a Mapping, got {type(stage_timings_ms).__name__}.",
            details={"received_type": type(stage_timings_ms).__name__},
        )

    assembled: dict[str, JsonValue] = {}

    if summary_metrics:
        for key, val in summary_metrics.items():
            key_str = sanitize_text(str(key), max_len=256)
            if key_str not in RESERVED_METRIC_KEYS:
                assembled[key_str] = to_json_value(val)

    if diagnostics:
        for key, val in diagnostics.items():
            key_str = sanitize_text(str(key), max_len=256)
            if key_str in DIAGNOSTIC_KEYS:
                assembled[key_str] = to_json_value(val)

    normalized_timings: dict[str, JsonValue] = {}
    for stage, ms in stage_timings_ms.items():
        if isinstance(ms, bool) or not isinstance(ms, int) or ms < 0:
            raise CheckResultError(
                f"Invalid timing value for stage '{stage}': {ms!r}. Expected non-negative int.",
                details={"stage": str(stage), "timing_ms": to_json_value(ms)},
            )
        normalized_timings[sanitize_text(str(stage), max_len=256)] = ms

    assembled["stage_timings_ms"] = normalized_timings
    return assembled
