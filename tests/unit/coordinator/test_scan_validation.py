from __future__ import annotations

import pytest

from datapulse.coordinator.scan_validation import (
    normalize_and_validate_mkv_number,
    parse_and_validate_request_ids,
    validate_automated_runner_auth,
    validate_environment,
    validate_scan_parameters,
    validate_source_system_filter,
)
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckValidationError,
)


@pytest.mark.parametrize("environment", ["DEV", " dev ", "TEST", "UAT", "prod"])
def test_environment_is_normalized(environment: str) -> None:
    assert validate_environment(environment) in {"DEV", "TEST", "UAT", "PROD"}


def test_environment_rejects_unknown_values() -> None:
    with pytest.raises(CheckValidationError):
        validate_environment("QA")


def test_mkv_number_is_trimmed_and_lowercased() -> None:
    assert normalize_and_validate_mkv_number("  MK-1042  ") == "mk-1042"


@pytest.mark.parametrize("value", ["", "   ", "abc"])
def test_mkv_number_requires_markers(value: str) -> None:
    with pytest.raises(CheckValidationError):
        normalize_and_validate_mkv_number(value)


def test_request_ids_parse_deduplicate_and_trim() -> None:
    assert parse_and_validate_request_ids(" 1001,1002,1001 ") == (1001, 1002)


@pytest.mark.parametrize("value", ["", "  ", ()])
def test_scan_accepts_empty_request_ids(value: str | tuple[()]) -> None:
    validated = validate_scan_parameters(
        environment="DEV",
        mkv_number="MK1042",
        request_ids=value,
    )
    assert validated.request_ids == ()


@pytest.mark.parametrize(
    "value",
    ["", "1,", "1.0", "True", "+1", "-1", "0", "1,  ,2", "１２", 1.0, True, -1, 0],
)
def test_request_ids_reject_invalid_values(value: object) -> None:
    with pytest.raises(CheckValidationError):
        parse_and_validate_request_ids(value)  # type: ignore[arg-type]


def test_source_system_filter_must_match_allowed_distinct_values() -> None:
    assert (
        validate_source_system_filter("  CRM  ", allowed_values=["ERP", "CRM", "LIMS"])
        == "CRM"
    )
    with pytest.raises(CheckValidationError):
        validate_source_system_filter("UNKNOWN", allowed_values=["CRM"])


def test_automated_runner_requires_all_auth_inputs() -> None:
    with pytest.raises(CheckConfigurationError):
        validate_automated_runner_auth(
            automated_run=True,
            auth_approved=True,
            has_non_interactive_credentials=False,
            engine_factory=lambda: object(),
        )


def test_scan_validation_resolves_promotion_chain() -> None:
    validated = validate_scan_parameters(
        environment="TEST",
        mkv_number=" MK1042 ",
        request_ids="20,21,20",
        source_system_filter=" CRM ",
        allowed_source_systems=["CRM"],
    )
    assert validated.promotion_environments == ("TEST", "UAT", "PROD")
    assert validated.request_ids == (20, 21)
