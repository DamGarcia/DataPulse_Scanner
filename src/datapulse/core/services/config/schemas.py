from enum import StrEnum

from pydantic import BaseModel, Field, field_validator


class EnvironmentTier(StrEnum):
    DEV = "DEV"
    TEST = "TEST"
    UAT = "UAT"
    PROD = "PROD"


class HealthCheckRequest(BaseModel):
    target_request_ids: list[int] = Field(
        ..., description="List of positive numeric request IDs to evaluate"
    )
    target_environment: EnvironmentTier = Field(
        default=EnvironmentTier.PROD, description="Target promotion environment tier"
    )
    source_system_name: str = Field(
        default="ERA",
        min_length=1,
        strip_whitespace=True,
        description="Source system identifier",
    )

    @field_validator("target_request_ids", mode="before")
    @classmethod
    def parse_comma_separated_ids(cls, v):
        if isinstance(v, str):
            parts = [part.strip() for part in v.split(",") if part.strip()]
            if not parts:
                raise ValueError("No valid request IDs provided.")
            numeric_ids = []
            for part in parts:
                if not part.isdigit():
                    raise ValueError(
                        f"Invalid request_id '{part}' - must be numeric only."
                    )
                numeric_ids.append(int(part))
            return numeric_ids
        return v
