"""
Single source of truth for all declarative domain contracts (datasets, checks, and suites).
Enforces immutability, discriminated union dispatch,
and fail-fast validation at the configuration boundary.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal, Self, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Discriminator,
    Field,
    JsonValue,
    StrictInt,
    StrictStr,
    Tag,
    field_validator,
    model_validator,
)

from datapulse.core.check_validation import (
    validate_non_negative_int,
    validate_row_bounds,
)
from datapulse.core.common import ColumnName, Identifier, QualifiedTableName, Severity

# Operational ceiling for sampled dataset views: 1,000,000 rows keeps profiling
# queries within sub-second latency and <512MB RAM budgets on standard worker nodes.
DEFAULT_MAX_SAMPLE_SIZE: int = 1_000_000
DEFAULT_MAX_OFFENDING_VALUES: int = 25

TargetEnvironment: TypeAlias = Literal["DEV", "TEST", "UAT", "PROD"]

ENVIRONMENT_PROMOTION_CHAIN: dict[TargetEnvironment, tuple[TargetEnvironment, ...]] = {
    "PROD": ("PROD",),
    "UAT": ("UAT", "PROD"),
    "TEST": ("TEST", "UAT", "PROD"),
    "DEV": ("DEV", "TEST", "UAT", "PROD"),
}

DEFAULT_DEDUP_KEY_FIELDS: tuple[str, ...] = (
    "test_item",
    "test_item_component",
    "test_item_component_key",
    "result_class",
    "result_subclass",
    "timepoint",
    "condition",
    "source_system_name",
    "batch_number",
    "subbatch_number",
    "mkv_number",
)

DEFAULT_METADATA_FIELDS: tuple[str, ...] = (
    "manufacturing_site_name",
    "supply_chain_stage",
    "manufacturing_stage_node",
    "manufacturing_process",
    "batch_utilization",
    "product_name",
    "item_code",
    "formulation",
    "specification_number",
    "stability_protocol",
    "uom",
    "acceptance_criteria",
    "template_name",
    "method_number",
)


def resolve_promotion_environments(
    target_environment: TargetEnvironment | None,
) -> tuple[TargetEnvironment, ...]:
    """Return the target environment and all higher promotion tiers in order."""
    if target_environment is None:
        return ()
    return ENVIRONMENT_PROMOTION_CHAIN[target_environment]


class _SpecModel(BaseModel):
    """Base model enforcing immutability and rejecting unknown configuration keys."""

    model_config = ConfigDict(frozen=True, extra="forbid")


def validate_sample_size(
    value: Any,
    *,
    max_sample_size: int = DEFAULT_MAX_SAMPLE_SIZE,
) -> int | None:
    """Validate that `sample_size` is None or a positive integer within operational bounds."""
    if value is None:
        return None

    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"sample_size must be a positive integer or None, "
            f"got {type(value).__name__}: {value!r}."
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
    sample_size: (
        Annotated[StrictInt, Field(ge=1, le=DEFAULT_MAX_SAMPLE_SIZE)] | None
    ) = None
    columns: tuple[ColumnName, ...] | None = None

    @field_validator("sample_size", mode="before")
    @classmethod
    def _validate_sample_size(cls, value: Any) -> int | None:
        """Fail fast with explicit diagnostics for 0, booleans, negative, or oversized limits."""
        return validate_sample_size(value, max_sample_size=DEFAULT_MAX_SAMPLE_SIZE)


CsvFilterValue: TypeAlias = StrictInt | StrictStr | tuple[StrictInt | StrictStr, ...]


class CsvFilter(_SpecModel):
    """Structured equality or membership filter applied while reading a CSV."""

    column: ColumnName
    operator: Literal["=", "RLIKE", "IN", "IS NOT NULL"] = "="
    value: CsvFilterValue | None = None
    case_insensitive: bool = False

    @model_validator(mode="after")
    def _validate_filter(self) -> Self:
        if self.operator == "IS NOT NULL":
            if self.value is not None or self.case_insensitive:
                raise ValueError(
                    "CSV IS NOT NULL filters cannot have a value or case modifier."
                )
        elif self.value is None:
            raise ValueError("CSV filters require a value.")
        elif self.operator == "IN":
            if not isinstance(self.value, tuple) or not self.value:
                raise ValueError("CSV IN filters require a non-empty sequence.")
            if self.case_insensitive:
                raise ValueError("CSV IN filters do not support case_insensitive.")
        elif isinstance(self.value, tuple):
            raise ValueError("CSV equality filters require a scalar value.")
        elif self.case_insensitive and not isinstance(self.value, str):
            raise ValueError(
                "case_insensitive CSV filters require a string equality value."
            )
        return self


class CsvDatasetSpec(BaseDatasetSpec):
    """Unified specification for delimited filesystem datasets."""

    kind: Literal["csv"] = "csv"
    path: Path
    delimiter: str = ","
    header: int
    encoding: str = "utf-8"
    datatype_map: dict[str, str] | None = None
    skip_blank_lines: bool = True
    filters: tuple[CsvFilter, ...] = ()


class DuckDBDatasetSpec(BaseDatasetSpec):
    """
    Specification for datasets residing in a local DuckDB database file
    or already registered within the active DuckDB execution connection.
    """

    kind: Literal["duckdb"] = "duckdb"
    database: Path | None = None
    schema_name: Identifier = Field(default="main", alias="schema")
    table_name: Identifier | None = None
    sql_query: str | None = None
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

    column: Identifier
    operator: Literal["=", "!=", ">", ">=", "<", "<=", "LIKE", "RLIKE", "IN"]
    value: Any
    case_insensitive: bool = False

    @model_validator(mode="after")
    def _validate_case_insensitive(self) -> Self:
        if self.case_insensitive and (
            self.operator != "=" or not isinstance(self.value, str)
        ):
            raise ValueError(
                "Case-insensitive Databricks filters require string equality."
            )
        return self


class DatabricksDatasetSpec(BaseDatasetSpec):
    """Unified specification for Databricks Unity Catalog tables."""

    kind: Literal["databricks"] = "databricks"
    catalog: Identifier
    schema_name: Identifier = Field(..., alias="schema")
    table_name: Identifier
    filters: tuple[DatabricksFilter, ...] = ()
    version: Annotated[StrictInt, Field(ge=0)] | None = None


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
    severity: Severity = Severity.CRITICAL
    description: str | None = None


class NotNullCheckSpec(_CheckSpecBase):
    """Check that target columns contain no nulls, or at most a permitted null ratio."""

    type: Literal["not_null"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)] | None = None
    exclude_columns: tuple[ColumnName, ...] = ()
    max_null_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class UniqueCheckSpec(_CheckSpecBase):
    """Check that target columns contain no duplicate values."""

    type: Literal["unique"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    max_allowed_duplicates: StrictInt = 0

    @field_validator("max_allowed_duplicates")
    @classmethod
    def _validate_max_allowed_duplicates(cls, value: int) -> int:
        return validate_non_negative_int(value, field_name="max_allowed_duplicates")


class RowCountCheckSpec(_CheckSpecBase):
    """Check that the dataset row count falls within acceptable bounds."""

    type: Literal["row_count"]
    min_rows: int | None = None
    max_rows: int | None = None

    @model_validator(mode="after")
    def _validate_row_bounds(self) -> Self:
        validate_row_bounds(self.min_rows, self.max_rows)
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
    """Compare configured target field values with approved baseline values."""

    type: Literal["cross_table_comparison"]
    baseline_table: QualifiedTableName
    dedup_key_fields: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    metadata_fields: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    compare_columns: tuple[ColumnName, ...] = ()
    compare_all_columns: bool = False
    target_environment: TargetEnvironment | None = None
    environment_catalogs: dict[TargetEnvironment, Identifier] = Field(
        default_factory=dict
    )
    baseline_schema: Identifier | None = None
    fuzzy_tolerance: Annotated[float, Field(ge=0.0, le=1.0)] = 0.8
    max_sample_values: Annotated[int, Field(ge=1, le=100)] = (
        DEFAULT_MAX_OFFENDING_VALUES
    )

    @property
    def effective_compare_columns(self) -> tuple[ColumnName, ...]:
        """Deduplicated union of metadata_fields and additional compare_columns."""
        return tuple(dict.fromkeys((*self.metadata_fields, *self.compare_columns)))

    @model_validator(mode="after")
    def _validate_column_roles(self) -> Self:
        """Ensure dedup_key_fields are unique and disjoint from compared value columns."""
        if len(set(self.dedup_key_fields)) != len(self.dedup_key_fields):
            raise ValueError("Duplicate columns are not permitted in dedup_key_fields.")
        if len(set(self.metadata_fields)) != len(self.metadata_fields):
            raise ValueError("Duplicate columns are not permitted in metadata_fields.")

        overlap = set(self.dedup_key_fields) & set(self.effective_compare_columns)
        if overlap:
            raise ValueError(
                "dedup_key_fields cannot overlap with metadata_fields "
                f"or compare_columns: {sorted(overlap)}"
            )
        return self


class ClusterDetectionCheckSpec(_CheckSpecBase):
    """Detect formatting/spelling clusters across categorical string columns."""

    type: Literal["cluster_detection"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)] | None = None
    exclude_columns: tuple[ColumnName, ...] = ()
    include_cluster_values: bool = True
    max_offending_values: Annotated[int, Field(ge=1, le=100)] = (
        DEFAULT_MAX_OFFENDING_VALUES
    )
    min_similarity_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.7
    max_distinct_threshold: Annotated[int, Field(ge=2)] | None = None


class LevenshteinNearMatchCheckSpec(_CheckSpecBase):
    """Identify near-match pairs among observed values using edit distance."""

    type: Literal["levenshtein_match"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)] | None = None
    exclude_columns: tuple[ColumnName, ...] = ()
    max_distance: Annotated[int, Field(ge=1)] = 3
    max_pct_difference: Annotated[float, Field(ge=0.0, le=100.0)] = 30.0
    max_distinct_threshold: Annotated[int, Field(ge=2)] = 500


class DataPatternAnomalyCheckSpec(_CheckSpecBase):
    """Detect configured structural pattern anomalies."""

    type: Literal["data_pattern_anomaly"]
    severity: Severity = Severity.WARNING
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)] | None = None
    exclude_columns: tuple[ColumnName, ...] = ()
    pattern: str | None = None
    check_whitespace: bool = True
    check_special_chars: bool = False
    check_embedded_uom: bool = False
    check_missing_uom_space: bool = False
    audit_date_formats: bool = False
    max_anomaly_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0

    @model_validator(mode="after")
    def _validate_unique_columns(self) -> Self:
        """Reject repeated column names so per-column results map unambiguously."""
        if self.columns is not None:
            counts = Counter(self.columns)
            duplicates = sorted(name for name, n in counts.items() if n > 1)
            if duplicates:
                raise ValueError(f"Duplicate columns are not permitted: {duplicates}")
        return self

    @model_validator(mode="after")
    def _validate_active_rules(self) -> Self:
        """Require at least one pattern or structural rule."""
        has_pattern = self.pattern is not None and bool(self.pattern.strip())
        has_rule = any(
            (
                has_pattern,
                self.check_whitespace,
                self.check_special_chars,
                self.check_embedded_uom,
                self.check_missing_uom_space,
                self.audit_date_formats,
            )
        )
        if not has_rule:
            raise ValueError(
                "DataPatternAnomalyCheckSpec requires a non-empty 'pattern' or "
                "at least one enabled structural rule."
            )
        return self


class DomainRuleScanCheckSpec(_CheckSpecBase):
    """Detect domain-specific value anomalies against recognized rule families."""

    type: Literal["domain_rule_scan"]
    severity: Severity = Severity.WARNING
    uom_comparison_table: QualifiedTableName | None = None


class PluginCheckSpec(_CheckSpecBase):
    """Fallback contract for third-party or custom plugin checks resolved at runtime."""

    type: Identifier
    params: dict[str, JsonValue] = Field(default_factory=dict)
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)] | None = None
    exclude_columns: tuple[ColumnName, ...] = ()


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
        "domain_rule_scan",
    }
)


def _check_spec_tag(value: Any) -> str:
    """Route built-in check types to strict models and unknown types to PluginCheckSpec."""
    raw = value.get("type") if isinstance(value, dict) else getattr(value, "type", None)
    if isinstance(raw, str) and raw in BUILTIN_CHECK_TYPES:
        return raw
    return "plugin"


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
    | Annotated[DomainRuleScanCheckSpec, Tag("domain_rule_scan")]
    | Annotated[PluginCheckSpec, Tag("plugin")],
    Discriminator(discriminator=_check_spec_tag),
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
