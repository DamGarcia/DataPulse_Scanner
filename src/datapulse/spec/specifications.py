"""
Architectural Role:
Single source of truth for all declarative domain contracts (datasets, checks, and suites).
Enforces immutability, discriminated union dispatch, and fail-fast validation at the configuration boundary.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    StrictInt,
    Tag,
    field_validator,
    model_validator,
)

# Reuse canonical Identifier and ColumnName types instead of redefining regexes in adapters
from datapulse.core.common import ColumnName, Identifier, Severity

# Operational ceiling for sampled dataset views: 1,000,000 rows keeps profiling
# queries within sub-second latency and <512MB RAM budgets on standard worker nodes.
DEFAULT_MAX_SAMPLE_SIZE: int = 1_000_000

class _SpecModel(BaseModel):
    """Base model enforcing immutability and rejecting unknown configuration keys."""

    # extra="forbid" turns a typo like `max_null_ration` into an error instead of a silently ignored rule.
    model_config = ConfigDict(frozen=True, extra="forbid")


def validate_sample_size(
    value: Any,
    *,
    max_sample_size: int = DEFAULT_MAX_SAMPLE_SIZE,
) -> int | None:
    """Validate that `sample_size` is None or a positive integer within operational bounds.

    Shared by `BaseDatasetSpec` (at parse time) and execution adapters (at runtime)
    so specs constructed via `model_construct()` cannot bypass upper or lower limits.
    """
    if value is None:
        return None

    # Reject booleans explicitly because `bool` is a subclass of `int` in Python
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"sample_size must be a positive integer or None, got {type(value).__name__}: {value!r}."
        )

    if value == 0:
        raise ValueError(
            "sample_size cannot be 0. Specify a positive integer (>= 1) or None for full scans."
        )

    if value < 0:
        raise ValueError(f"sample_size must be a positive integer (>= 1), got {value}.")

    if value > max_sample_size:
        raise ValueError(
            f"sample_size ({value:,}) exceeds the maximum permitted operational limit "
            f"of {max_sample_size:,} rows."
        )

    return value
# ============================================================================
# Unified Dataset Specifications
# ============================================================================


class BaseDatasetSpec(_SpecModel):
    """Base contract defining source-agnostic ingestion semantics."""

    name: Identifier
    # Enforce strict integer bounds (1 <= sample_size <= DEFAULT_MAX_SAMPLE_SIZE) across all sources
    sample_size: (
        Annotated[StrictInt, Field(ge=1, le=DEFAULT_MAX_SAMPLE_SIZE)] | None
    ) = None
    columns: tuple[ColumnName, ...] | None = None

    @field_validator("sample_size", mode="before")
    @classmethod
    def _validate_sample_size(cls, value: Any) -> int | None:
        """Fail fast with explicit diagnostics for 0, booleans, negative, or oversized limits."""
        return validate_sample_size(value, max_sample_size=DEFAULT_MAX_SAMPLE_SIZE)


class CsvDatasetSpec(BaseDatasetSpec):
    """Unified specification for delimited filesystem datasets."""

    kind: Literal["csv"] = "csv"
    path: Path
    delimiter: str = ","
    header: int | None = 0
    encoding: str = "utf-8"
    datatype_map: dict[str, str] | None = None
    skip_blank_lines: bool = True

class DuckDBDatasetSpec(BaseDatasetSpec):
    """
    Specification for datasets residing in a local DuckDB database file
    or already registered within the active DuckDB execution connection.
    """

    # Discriminator tag allowing SuiteSpec to dispatch polymorphically across dataset types
    kind: Literal["duckdb"] = "duckdb"

    # Optional path to an external .duckdb file; None targets the active in-memory/session DB
    database: Path | None = None

    # Default to DuckDB's standard 'main' schema while enforcing Identifier injection safety
    schema_name: Identifier = Field(default="main", alias="schema")

    # Mutually exclusive target: either a catalog table/view name OR a read-only SELECT query
    table_name: Identifier | None = None
    sql_query: str | None = None

    # Open external database files in read-only mode by default to prevent accidental mutations
    read_only: bool = True

    @model_validator(mode="after")
    def _validate_target_exclusivity(self) -> Self:
        """Fail fast at parse time if neither or both of table_name and sql_query are set."""
        has_table = self.table_name is not None
        has_query = self.sql_query is not None and bool(self.sql_query.strip())

        if has_table == has_query:
            raise ValueError(
                "DuckDBDatasetSpec requires exactly one of 'table_name' or 'sql_query'."
            )
        return self

class DatabricksFilter(_SpecModel):
    """Structured, SQL-injection-safe filter predicate."""

    # Enforcing ColumnName here guarantees identifier safety at parse time
    column: ColumnName
    operator: Literal["=", "!=", ">", ">=", "<", "<=", "LIKE", "IN"]
    value: Any


class DatabricksDatasetSpec(BaseDatasetSpec):
    """Unified specification for Databricks Unity Catalog tables."""

    kind: Literal["databricks"] = "databricks"
    catalog: Identifier
    schema_name: Identifier = Field(..., alias="schema")
    table_name: Identifier
    filters: tuple[DatabricksFilter, ...] = ()


# Discriminated union routing dataset payloads via the `kind` literal
DatasetSpec = Annotated[
    Annotated[CsvDatasetSpec, Tag("csv")]
    | Annotated[DuckDBDatasetSpec, Tag("duckdb")]
    | Annotated[DatabricksDatasetSpec, Tag("databricks")],
    Discriminator("kind"),
]


# ============================================================================
# Data-Quality Check Specifications
# ============================================================================


class _CheckSpecBase(_SpecModel):
    """Common fields shared by every check specification, regardless of type."""

    name: Identifier
    # Fail-loud default: an omitted severity blocks the pipeline rather than silently passing bad data.
    severity: Severity = Severity.CRITICAL
    description: str | None = None


class NotNullCheckSpec(_CheckSpecBase):
    """Check that target columns contain no nulls, or at most a permitted null ratio."""

    type: Literal["not_null"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    max_null_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class UniqueCheckSpec(_CheckSpecBase):
    """Check that target columns contain no duplicate values."""

    type: Literal["unique"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    max_allowed_duplicates: Annotated[int, Field(ge=0)] = 0


class RowCountCheckSpec(_CheckSpecBase):
    """Check that the dataset row count falls within acceptable bounds."""

    type: Literal["row_count"]
    min_rows: Annotated[int, Field(ge=0)] | None = None
    max_rows: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def _validate_row_bounds(self) -> Self:
        """Ensure minimum row count does not exceed maximum row count."""
        if (
            self.min_rows is not None
            and self.max_rows is not None
            and self.min_rows > self.max_rows
        ):
            raise ValueError("min_rows cannot exceed max_rows.")

        return self


class SchemaRegressionCheckSpec(_CheckSpecBase):
    """Check that the dataset schema has not regressed relative to its baseline."""

    type: Literal["schema_regression"]
    allow_added_columns: bool = True


class DriftCheckSpec(_CheckSpecBase):
    """Check that column distributions have not drifted beyond an allowed threshold."""

    type: Literal["drift"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    threshold: Annotated[float, Field(gt=0.0)]


class CrossTableComparisonCheckSpec(_CheckSpecBase):
    """Check data parity or row differentials between the target dataset and a baseline table."""

    type: Literal["cross_table_comparison"]
    baseline_table: Identifier
    join_keys: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    compare_columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    max_mismatch_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class ClusterDetectionCheckSpec(_CheckSpecBase):
    """Detect clusters and outliers across numerical dimensions."""

    type: Literal["cluster_detection"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]

    # DBSCAN clustering parameters
    eps: Annotated[float, Field(gt=0.0)] = 0.5
    min_samples: Annotated[int, Field(ge=1)] = 5

    # Cluster quality thresholds
    min_similarity_ratio: Annotated[
        float,
        Field(ge=0.0, le=1.0),
    ] = 0.8

    max_outlier_ratio: Annotated[
        float,
        Field(ge=0.0, le=1.0),
    ] = 0.05


class LevenshteinNearMatchCheckSpec(_CheckSpecBase):
    """Identify near-match string anomalies using Levenshtein edit distance."""

    type: Literal["levenshtein_match"]
    column: ColumnName
    reference_values: Annotated[tuple[str, ...], Field(min_length=1)]
    max_distance: Annotated[int, Field(ge=1)] = 2
    max_violation_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class DataPatternAnomalyCheckSpec(_CheckSpecBase):
    """Detect structural regex or format pattern violations in text fields."""

    type: Literal["data_pattern_anomaly"]
    column: ColumnName
    pattern: str
    max_anomaly_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class PluginCheckSpec(_CheckSpecBase):
    """Fallback contract for third-party or custom plugin checks resolved at runtime."""

    type: Identifier
    params: dict[str, JsonValue] = Field(default_factory=dict)


BUILTIN_CHECK_TYPES: frozenset[str] = frozenset(
    {
        "not_null",
        "unique",
        "row_count",
        "schema_regression",
        "drift",
        "cross_table_comparison",
        "cluster_detection",
        "levenshtein_match",
        "data_pattern_anomaly",
    }
)


def _check_spec_tag(value: Any) -> str:
    """Route built-in check types to strict models and unknown types to PluginCheckSpec."""
    raw = value.get("type") if isinstance(value, dict) else getattr(value, "type", None)
    if isinstance(raw, str) and raw in BUILTIN_CHECK_TYPES:
        return raw
    return "plugin"


# Callable discriminator: built-in types route to their strict model; everything else falls
# through to PluginCheckSpec. A plain `Field(discriminator="type")` cannot perform this fallback.
CheckSpec = Annotated[
    Annotated[NotNullCheckSpec, Tag("not_null")]
    | Annotated[UniqueCheckSpec, Tag("unique")]
    | Annotated[RowCountCheckSpec, Tag("row_count")]
    | Annotated[SchemaRegressionCheckSpec, Tag("schema_regression")]
    | Annotated[DriftCheckSpec, Tag("drift")]
    | Annotated[CrossTableComparisonCheckSpec, Tag("cross_table_comparison")]
    | Annotated[ClusterDetectionCheckSpec, Tag("cluster_detection")]
    | Annotated[LevenshteinNearMatchCheckSpec, Tag("levenshtein_match")]
    | Annotated[DataPatternAnomalyCheckSpec, Tag("data_pattern_anomaly")]
    | Annotated[PluginCheckSpec, Tag("plugin")],
    Discriminator(_check_spec_tag),
]


# ============================================================================
# Top-Level Suite Specification
# ============================================================================


class SuiteSpec(_SpecModel):
    """Root specification binding a target DatasetSpec to an ordered tuple of CheckSpecs."""

    name: Identifier
    dataset: DatasetSpec
    checks: Annotated[tuple[CheckSpec, ...], Field(min_length=1)]

    @model_validator(mode="after")
    def _check_names_unique(self) -> Self:
        """Enforce unique check names within a suite so audit results map unambiguously."""
        counts = Counter(check.name for check in self.checks)
        duplicates = sorted(name for name, n in counts.items() if n > 1)
        if duplicates:
            raise ValueError(f"Duplicate check names are not permitted: {duplicates}")
        return self
