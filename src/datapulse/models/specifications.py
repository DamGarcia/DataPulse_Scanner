"""Define dataset and check specifications, including validation and plugin check dispatch."""

from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    Tag,
    model_validator,
)

from datapulse.models.common import ColumnName, Identifier, Severity


class _SpecModel(BaseModel):
    """Base class for all spec models, with frozen=True and extra="forbid"."""

    # extra="forbid" turns a typo like `max_null_ration` into an error instead of a silently ignored rule.
    model_config = ConfigDict(frozen=True, extra="forbid")


class CsvDataset(_SpecModel):
    """A dataset that is a single CSV file, with a logical name and a path to the file."""

    # `kind` is stored now so a future DatabricksDataset can join as a discriminated union
    # without changing existing spec files.
    kind: Literal["csv"] = "csv"
    # Logical name, not the path: baselines are keyed by this, so moving the file keeps history.
    name: Identifier
    path: Path


class _CheckSpecBase(_SpecModel):
    """The common fields of every check spec, regardless of type."""

    name: Identifier
    # Fail-loud default: a forgotten severity blocks the pipeline rather than letting bad data through.
    severity: Severity = Severity.CRITICAL
    description: str | None = None


class NotNullCheckSpec(_CheckSpecBase):
    """Check that a column has no nulls, or at most a given ratio of nulls."""

    type: Literal["not_null"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    max_null_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class UniqueCheckSpec(_CheckSpecBase):
    """Check that a column has no duplicates."""

    type: Literal["unique"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]


class SchemaRegressionCheckSpec(_CheckSpecBase):
    """Check that the schema has not changed since the baseline."""

    type: Literal["schema_regression"]
    allow_added_columns: bool = True


class DriftCheckSpec(_CheckSpecBase):
    """Check that a column's values have not drifted too far from the baseline."""

    type: Literal["drift"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    # Drift method and metric are undecided (open item O4); only the threshold is fixed for now.
    threshold: Annotated[float, Field(gt=0.0)]


class PluginCheckSpec(_CheckSpecBase):
    """Any `type` that is not built in. The registry decides later whether it exists."""

    type: Identifier
    params: dict[str, JsonValue] = Field(default_factory=dict)


BUILTIN_CHECK_TYPES: frozenset[str] = frozenset(
    {"not_null", "unique", "schema_regression", "drift"}
)


def _check_spec_tag(value: Any) -> str:
    raw = value.get("type") if isinstance(value, dict) else getattr(value, "type", None)
    if isinstance(raw, str) and raw in BUILTIN_CHECK_TYPES:
        return raw
    return "plugin"


# Callable discriminator: built-in types route to their strict model; everything else falls
# through to PluginCheckSpec. A plain `Field(discriminator="type")` cannot do this fallback.
CheckSpec = Annotated[
    Annotated[NotNullCheckSpec, Tag("not_null")]
    | Annotated[UniqueCheckSpec, Tag("unique")]
    | Annotated[SchemaRegressionCheckSpec, Tag("schema_regression")]
    | Annotated[DriftCheckSpec, Tag("drift")]
    | Annotated[PluginCheckSpec, Tag("plugin")],
    Discriminator(_check_spec_tag),
]


class Suite(_SpecModel):
    name: Identifier
    dataset: CsvDataset
    checks: Annotated[tuple[CheckSpec, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _check_names_unique(self) -> Self:
        counts = Counter(check.name for check in self.checks)
        duplicates = sorted(name for name, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(f"duplicate check names: {duplicates}")
        return self
