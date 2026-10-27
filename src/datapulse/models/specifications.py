"""Define dataset and advanced check specifications for cross-table comparison, clustering, Levenshtein matching, and pattern anomalies."""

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

    model_config = ConfigDict(frozen=True, extra="forbid")


class CsvDataset(_SpecModel):
    """A dataset that is a single CSV file, with a logical name and a path to the file."""

    kind: Literal["csv"] = "csv"
    name: Identifier
    path: Path
    delimiter: str = ","
    header: bool = True
    encoding: str = "utf-8"
    sample_size: int = -1

    columns_dtype: dict[str, str] = Field(default_factory=dict)
    ignore_errors: bool = False
    strict_mode: bool = True
    null_padding: bool = False


class _CheckSpecBase(_SpecModel):
    """The common fields of every check spec, regardless of type."""

    name: Identifier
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
    threshold: Annotated[float, Field(gt=0.0)]


class CrossTableComparisonCheckSpec(_CheckSpecBase):
    """Check data parity or row differentials between the target dataset and an L3 baseline table."""

    type: Literal["cross_table_comparison"]
    baseline_table: Identifier
    join_keys: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    compare_columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    max_mismatch_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class ClusterDetectionCheckSpec(_CheckSpecBase):
    """Detect within-table density or outlier clusters across specified numerical dimensions."""

    type: Literal["cluster_detection"]
    columns: Annotated[tuple[ColumnName, ...], Field(min_length=1)]
    eps: Annotated[float, Field(gt=0.0)] = 0.5  # Distance epsilon for density grouping
    min_samples: Annotated[int, Field(ge=1)] = 5
    max_outlier_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.05


class LevenshteinMatchCheckSpec(_CheckSpecBase):
    """Identify OCR near-match pairs using string distance metrics against reference values."""

    type: Literal["levenshtein_match"]
    column: ColumnName
    reference_values: Annotated[tuple[str, ...], Field(min_length=1)]
    max_distance: Annotated[int, Field(ge=1)] = 2
    max_violation_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class DataPatternAnomalyCheckSpec(_CheckSpecBase):
    """Detect structural regex or format pattern violations in ingested text fields (e.g., lot numbers)."""

    type: Literal["data_pattern_anomaly"]
    column: ColumnName
    pattern: str  # Regular expression pattern
    max_anomaly_ratio: Annotated[float, Field(ge=0.0, le=1.0)] = 0.0


class PluginCheckSpec(_CheckSpecBase):
    """Any `type` that is not built in. The registry decides later whether it exists."""

    type: Identifier
    params: dict[str, JsonValue] = Field(default_factory=dict)


BUILTIN_CHECK_TYPES: frozenset[str] = frozenset(
    {
        "not_null",
        "unique",
        "schema_regression",
        "drift",
        "cross_table_comparison",
        "cluster_detection",
        "levenshtein_match",
        "data_pattern_anomaly",
    }
)


def _check_spec_tag(value: Any) -> str:
    raw = value.get("type") if isinstance(value, dict) else getattr(value, "type", None)
    if isinstance(raw, str) and raw in BUILTIN_CHECK_TYPES:
        return raw
    return "plugin"


CheckSpec = Annotated[
    Annotated[NotNullCheckSpec, Tag("not_null")]
    | Annotated[UniqueCheckSpec, Tag("unique")]
    | Annotated[SchemaRegressionCheckSpec, Tag("schema_regression")]
    | Annotated[DriftCheckSpec, Tag("drift")]
    | Annotated[CrossTableComparisonCheckSpec, Tag("cross_table_comparison")]
    | Annotated[ClusterDetectionCheckSpec, Tag("cluster_detection")]
    | Annotated[LevenshteinMatchCheckSpec, Tag("levenshtein_match")]
    | Annotated[DataPatternAnomalyCheckSpec, Tag("data_pattern_anomaly")]
    | Annotated[PluginCheckSpec, Tag("plugin")],
    Discriminator(_check_spec_tag),
]


class SuiteSpec(_SpecModel):
    """A suite of checks to run against a dataset, with a unique name."""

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
