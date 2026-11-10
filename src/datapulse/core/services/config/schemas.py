"""Define configuration schemas and validation requests with strict type safety."""

from enum import StrEnum
from typing import Annotated, Any

from pydantic import BaseModel, Field, StringConstraints, field_validator


class EnvironmentTier(StrEnum):
    """Supported promotion environment tiers."""

    DEV = "DEV"
    TEST = "TEST"
    UAT = "UAT"
    PROD = "PROD"


class HealthCheckRequest(BaseModel):
    """Request payload for evaluating target health and environment promotion readiness."""

    target_request_ids: list[int] = Field(
        ..., description="List of positive numeric request IDs to evaluate"
    )
    target_environment: EnvironmentTier = Field(
        default=EnvironmentTier.PROD, description="Target promotion environment tier"
    )
    # Use Annotated with StringConstraints for V2-compliant string transformations like whitespace stripping
    source_system_name: Annotated[str, StringConstraints(strip_whitespace=True)] = (
        Field(
            default="ERA",
            min_length=1,
            description="Source system identifier",
        )
    )

    @field_validator("target_request_ids", mode="before")
    @classmethod
    def parse_comma_separated_ids(cls, v: Any) -> list[int] | Any:
        """Parse comma-separated request IDs into a list of integers before validation."""
        if isinstance(v, str):
            parts = [part.strip() for part in v.split(",") if part.strip()]
            if not parts:
                raise ValueError("No valid request IDs provided.")
            numeric_ids: list[int] = []
            for part in parts:
                if not part.isdigit():
                    raise ValueError(
                        f"Invalid request_id '{part}' - must be numeric only."
                    )
                numeric_ids.append(int(part))
            return numeric_ids
        return v
