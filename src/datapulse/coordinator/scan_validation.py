from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, get_args

from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckValidationError,
)
from datapulse.spec.specifications import (
    ENVIRONMENT_PROMOTION_CHAIN,
    TargetEnvironment,
    resolve_promotion_environments,
)

VALID_ENVIRONMENTS: frozenset[str] = frozenset(get_args(TargetEnvironment))


@dataclass(frozen=True)
class ValidatedScanParameters:
    """Normalized scan parameters verified prior to suite execution."""

    environment: TargetEnvironment
    promotion_environments: tuple[TargetEnvironment, ...]
    mkv_number: str
    request_ids: tuple[int, ...]
    source_system_filter: str | None = None

    @property
    def era_document_ids(self) -> tuple[int, ...]:
        """Alias reflecting that request_id and era_document_id represent the same ID."""
        return self.request_ids

    @property
    def task_ids(self) -> tuple[int, ...]:
        """Alias reflecting that task_id maps to the same document identifier."""
        return self.request_ids


def normalize_and_validate_mkv_number(mkv_number: str) -> str:
    """Trim, lowercase, and require 'mk' or 'v' in mkv_number."""
    if not isinstance(mkv_number, str):
        raise CheckValidationError(
            "mkv_number must be a string.",
            details={"field": "mkv_number"},
        )
    normalized = mkv_number.strip().lower()
    if not normalized:
        raise CheckValidationError(
            "mkv_number is required and cannot be empty.",
            details={"field": "mkv_number"},
        )
    if "mk" not in normalized and "v" not in normalized:
        raise CheckValidationError(
            "mkv_number must contain 'mk' or 'v' (case-insensitive).",
            details={"field": "mkv_number"},
        )
    return normalized


def parse_and_validate_request_ids(
    raw_request_ids: str | Sequence[int | str],
) -> tuple[int, ...]:
    """Parse comma-separated or sequence request_ids into deduplicated positive integers (> 0)."""
    if isinstance(raw_request_ids, str):
        parts = [item.strip() for item in raw_request_ids.split(",")]
        if not parts or any(part == "" for part in parts):
            raise CheckValidationError(
                "request_id must contain one or more comma-separated positive integers.",
                details={"field": "request_id"},
            )
        tokens: list[Any] = parts
    elif isinstance(raw_request_ids, Sequence) and not isinstance(
        raw_request_ids, (bytes, bytearray)
    ):
        tokens = list(raw_request_ids)
        if not tokens:
            raise CheckValidationError(
                "request_id cannot be empty.",
                details={"field": "request_id"},
            )
    else:
        raise CheckValidationError(
            "request_id must be a comma-separated string or sequence of positive integers.",
            details={"field": "request_id"},
        )

    parsed_ids: list[int] = []
    for token in tokens:
        if isinstance(token, bool):
            raise CheckValidationError(
                "request_id values must be positive integers, not booleans.",
                details={"field": "request_id"},
            )
        if isinstance(token, int):
            value = token
        elif isinstance(token, str):
            cleaned = token.strip()
            if re.fullmatch(r"[0-9]+", cleaned) is None:
                raise CheckValidationError(
                    "Each request_id must be a positive integer with no decimals or signs.",
                    details={"field": "request_id"},
                )
            value = int(cleaned)
        else:
            raise CheckValidationError(
                "Each request_id must be a positive integer.",
                details={"field": "request_id"},
            )

        if value <= 0:
            raise CheckValidationError(
                "Each request_id must be a positive integer greater than zero.",
                details={"field": "request_id"},
            )
        parsed_ids.append(value)

    return tuple(dict.fromkeys(parsed_ids))


def validate_environment(environment: str) -> TargetEnvironment:
    """Validate target environment against supported promotion chain tiers."""
    if not isinstance(environment, str):
        raise CheckValidationError(
            "environment must be a valid target environment name.",
            details={"field": "environment"},
        )
    env_upper = environment.strip().upper()
    if env_upper not in VALID_ENVIRONMENTS or env_upper not in ENVIRONMENT_PROMOTION_CHAIN:
        raise CheckValidationError(
            f"Unsupported environment '{environment}'. "
            f"Expected one of {sorted(VALID_ENVIRONMENTS)}.",
            details={"field": "environment"},
        )
    return env_upper


def validate_source_system_filter(
    source_system_filter: str | None,
    *,
    allowed_values: Sequence[str] | None = None,
) -> str | None:
    """Validate the source-system filter against dataset values."""
    if source_system_filter is None:
        return None
    if not isinstance(source_system_filter, str):
        raise CheckValidationError(
            "source_system_filter must be a string.",
            details={"field": "source_system_filter"},
        )
    cleaned = source_system_filter.strip()
    if not cleaned:
        raise CheckValidationError(
            "source_system_filter cannot be blank.",
            details={"field": "source_system_filter"},
        )
    if allowed_values is not None:
        allowed_set = {
            item.strip() for item in allowed_values if isinstance(item, str) and item.strip()
        }
        if cleaned not in allowed_set:
            raise CheckValidationError(
                "source_system_filter must match a distinct value available "
                "for the selected environment.",
                details={"field": "source_system_filter"},
            )
    return cleaned


def validate_automated_runner_auth(
    *,
    automated_run: bool,
    auth_approved: bool = False,
    engine_factory: Callable[..., Any] | None = None,
    has_non_interactive_credentials: bool = False,
) -> None:
    """Fail fast before execution when an automated run lacks approved non-interactive auth."""
    if not automated_run:
        return
    if not auth_approved or not has_non_interactive_credentials or engine_factory is None:
        raise CheckConfigurationError(
            "Automated runner execution requires approved non-interactive "
            "credentials and an engine factory."
        )


def validate_scan_parameters(
    *,
    environment: str,
    mkv_number: str,
    request_ids: str | Sequence[int | str],
    source_system_filter: str | None = None,
    allowed_source_systems: Sequence[str] | None = None,
    automated_run: bool = False,
    auth_approved: bool = False,
    engine_factory: Callable[..., Any] | None = None,
    has_non_interactive_credentials: bool = False,
) -> ValidatedScanParameters:
    """Validate and normalize all scan parameters prior to building specs or running a suite."""
    validate_automated_runner_auth(
        automated_run=automated_run,
        auth_approved=auth_approved,
        engine_factory=engine_factory,
        has_non_interactive_credentials=has_non_interactive_credentials,
    )
    valid_env = validate_environment(environment)
    valid_mkv = normalize_and_validate_mkv_number(mkv_number)
    if (isinstance(request_ids, str) and not request_ids.strip()) or (
        not isinstance(request_ids, (str, bytes, bytearray))
        and isinstance(request_ids, Sequence)
        and not request_ids
    ):
        valid_ids: tuple[int, ...] = ()
    else:
        valid_ids = parse_and_validate_request_ids(request_ids)
    valid_source = validate_source_system_filter(
        source_system_filter,
        allowed_values=allowed_source_systems,
    )
    return ValidatedScanParameters(
        environment=valid_env,
        promotion_environments=resolve_promotion_environments(valid_env),
        mkv_number=valid_mkv,
        request_ids=valid_ids,
        source_system_filter=valid_source,
    )
