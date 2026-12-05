
"""Unit tests for telemetry normalization, diagnostics, and secret redaction.

Verifies:
    - JSON-compatible value normalization and type conversion.
    - Circular reference detection and cycle redaction.
    - Non-finite floating-point value handling.
    - Deterministic ordering of unordered collections.
    - Error diagnostic construction and metadata preservation.
    - Credential and sensitive-value redaction in error messages.
    - Preservation of structured CheckError diagnostic details.
"""

from __future__ import annotations

from typing import Any

import pytest

from datapulse.core.check_exceptions import CheckError
from datapulse.core.check_telemetry import (
    build_error_diagnostics,
    to_json_value,
)

# ============================================================================
# JSON Normalization
# ============================================================================


def test_to_json_value_handles_cycles_non_finite_floats_and_sets() -> None:
    """to_json_value() breaks cycles, nullifies non-finite floats, and orders sets."""
    cyclic: dict[str, Any] = {"ok": 1}
    cyclic["self"] = cyclic

    payload = {
        "cycle": cyclic,
        "nan": float("nan"),
        "inf": float("inf"),
        "tags": {"b", "a"},
        "raw_bytes": b"hello",
    }

    coerced = to_json_value(payload)

    assert isinstance(coerced, dict)
    assert coerced["nan"] is None
    assert coerced["inf"] is None
    assert coerced["tags"] == ["a", "b"]
    assert coerced["raw_bytes"] == "hello"

    coerced_cycle = coerced["cycle"]
    assert isinstance(coerced_cycle, dict)
    assert coerced_cycle["self"] == "[REDACTED_CYCLE]"


# ============================================================================
# Error Diagnostics
# ============================================================================


def test_error_diagnostics_redact_secrets_and_preserve_check_error_details() -> None:
    """Error diagnostics redact credentials and retain CheckError details."""
    exc = CheckError(
        "failed with token=secret123 and password=hunter2",
        details={"api_key=abc999": "val", "count": 2},
    )

    diagnostics = build_error_diagnostics(
        exc,
        stage="run_check",
        summary_metrics={"count": 5},
    )

    assert "secret123" not in str(diagnostics["error_message"])
    assert "hunter2" not in str(diagnostics["error_message"])
    assert "[REDACTED]" in str(diagnostics["error_message"])

    assert diagnostics["exception_type"] == "CheckError"
    assert diagnostics["error_details"]["count"] == 2  # type: ignore[index]


@pytest.mark.parametrize(
    "secret",
    [
        "token=secret123",
        "password=hunter2",
        "api_key=abc999",
    ],
)
def test_error_diagnostics_do_not_expose_credentials(
    secret: str,
) -> None:
    """Diagnostic messages do not expose common credential values."""
    exc = CheckError(f"Operation failed: {secret}")

    diagnostics = build_error_diagnostics(
        exc,
        stage="run_check",
        summary_metrics=None,
    )

    assert secret.split("=", maxsplit=1)[1] not in str(
        diagnostics["error_message"]
    )
    assert "[REDACTED]" in str(diagnostics["error_message"])
