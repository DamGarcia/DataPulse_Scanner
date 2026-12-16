"""Domain models for dataset schema baselines, baseline origin, and drift findings"""

from collections import Counter
from enum import StrEnum
from typing import Annotated, Literal, Self
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from datapulse.core.common import ColumnName, Identifier, UtcDatetime


class BaselineOrigin(StrEnum):
    """How the schema baseline was created."""

    AUTO_FIRST_RUN = (
        "AUTO_FIRST_RUN"  # unreviewed: whatever the data looked like on day one
    )
    EXPLICIT_UPDATE = "EXPLICIT_UPDATE"  # a person ran `baseline update`


class ColumnSchema(BaseModel):
    """The schema of a single column in a baseline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: ColumnName
    dtype: str  # DuckDB type name, e.g. "BIGINT"
    # Named statistics for drift checks.
    stats: dict[str, float] = Field(default_factory=dict)


class SchemaBaseline(BaseModel):
    """The schema baseline for a dataset, used to detect drift."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_name: Identifier
    environment: Literal["DEV", "TEST", "UAT", "PROD"]
    catalog: Identifier
    source_relation: str | None = None
    # Append-only history: an update inserts version N+1;
    # the current baseline is the highest version.
    version: Annotated[int, Field(ge=1)]
    origin: BaselineOrigin
    columns: Annotated[tuple[ColumnSchema, ...], Field(min_length=1)]
    created_at: UtcDatetime
    created_by: Annotated[str, Field(min_length=1)]
    source_run_id: UUID | None = None

    @model_validator(mode="after")
    def _column_names_unique(self) -> Self:
        counts = Counter(c.name for c in self.columns)
        duplicates = sorted(name for name, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(f"duplicate column names: {duplicates}")
        return self


class DriftEvent(BaseModel):
    """A single drift event, e.g. a column's name has changed."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: UUID
    check_name: Identifier
    column_name: ColumnName
    metric: str
    observed: float
    threshold: float
    baseline_version: Annotated[int, Field(ge=1)]
