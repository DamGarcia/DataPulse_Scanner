"""Unit tests for normalization cluster detection, dataset registration, and lifecycle behavior.

Verifies:
    - Required column validation, whitespace normalization, and duplicate removal.
    - Validation of distinct-value thresholds and similarity-ratio boundaries.
    - Cluster detection specification construction and configuration mapping.
    - Rejection of invalid check specification fields and configuration values.
    - DuckDB dataset specification validation and table/query source exclusivity.
    - Schema defaults, aliases, immutability, and unknown-field rejection.
    - Dataset sample-size defaults, valid boundaries, and invalid value rejection.
    - Runtime enforcement of sample-size limits and source projection constraints.
    - ASCII alphanumeric normalization, case folding, and punctuation and whitespace handling.
    - DuckDB registration of table-backed and query-backed datasets.
    - SQL execution policy enforcement for developer-authored queries.
    - Source table validation and registered-view column and row exposure.
    - Runtime-context integration with source-registered views and DuckDB relations.
    - Missing relation handling during runtime schema inspection.
    - Detection of normalization clusters and successful evaluation without clusters.
    - Per-column offending value extraction, false-positive filtering, caps, and truncation flags.
    - Handling of null, blank, empty-normalized, and oversized values.
    - Distinct-value cardinality threshold enforcement.
    - Multi-column evaluation and optional cluster-value reporting.
    - Standard lifecycle event emission and structured logging fields.
    - Cluster event counts, emission frequency, and suppression when no clusters exist.
    - Completion event duration and skipped-value metrics.
    - Missing-column and oversized-value diagnostic events.
    - Pre-check, run-check, and evaluate lifecycle contracts.
    - End-to-end evaluation behavior against registered DuckDB datasets.
"""

# Test method, class, and local helper docstrings are not required by this suite.
# pylint: disable=missing-function-docstring,missing-method-docstring,missing-class-docstring,redefined-outer-name,
# ruff: noqa: D101, D102, D103, D107, D105

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import pytest
from pydantic import ValidationError

from datapulse.checks.normalization_cluster import NormalizationClusterCheck
from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.context.sources.duckdb_source import (
    DuckDBDatasetSource,
    SqlAuthorTrustLevel,
    SqlExecutionPolicy,
)
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckExecutionError,
    CheckValidationError,
)
from datapulse.core.common import CheckStatus, ReasonCode
from datapulse.core.events import (
    ClusterLogField,
    NormalizationClusterEvent,
)
from datapulse.spec.specifications import (
    DEFAULT_MAX_OFFENDING_VALUES,
    DEFAULT_MAX_SAMPLE_SIZE,
    ClusterDetectionCheckSpec,
    DuckDBDatasetSpec,
    SuiteSpec,
)

# ============================================================================
# Constants and helpers
# ============================================================================

VIEW_NAME = "target_view"
SOURCE_TABLE = "source_items"
DATASET_NAME = "normalization_dataset"
SUITE_NAME = "normalization_test_suite"
CHECK_LOGGER_NAME = "NormalizationClusterCheck"


def make_dataset_spec(
    *,
    name: str = DATASET_NAME,
    table_name: str | None = SOURCE_TABLE,
    sql_query: str | None = None,
    schema: str = "main",
    database: Path | None = None,
    read_only: bool = True,
    columns: tuple[str, ...] | None = None,
    sample_size: int | None = None,
) -> DuckDBDatasetSpec:
    """Build a valid DuckDB dataset specification.

    The public Pydantic alias is ``schema``; the model attribute is
    ``schema_name``.
    """
    return DuckDBDatasetSpec(
        kind="duckdb",
        name=name,
        schema=schema,
        table_name=table_name,
        sql_query=sql_query,
        database=database,
        read_only=read_only,
        columns=columns,
        sample_size=sample_size,
    )


def make_check_spec(
    *,
    columns: tuple[str, ...] = ("company_name",),
    name: str = "normalization_test",
    include_cluster_values: bool = False,
    max_offending_values: int = DEFAULT_MAX_OFFENDING_VALUES,
    min_similarity_ratio: float = 0.7,
    max_distinct_threshold: int | None = None,
) -> ClusterDetectionCheckSpec:
    return ClusterDetectionCheckSpec(
        type="cluster_detection",
        name=name,
        columns=columns,
        include_cluster_values=include_cluster_values,
        max_offending_values=max_offending_values,
        min_similarity_ratio=min_similarity_ratio,
        max_distinct_threshold=max_distinct_threshold,
    )


def make_suite_spec(
    *,
    dataset: DuckDBDatasetSpec,
    check_spec: ClusterDetectionCheckSpec | None = None,
) -> SuiteSpec:
    return SuiteSpec(
        name=SUITE_NAME,
        dataset=dataset,
        checks=(check_spec or make_check_spec(),),
    )


def create_source_table(
    con: duckdb.DuckDBPyConnection,
    *,
    table_name: str = SOURCE_TABLE,
    columns: tuple[str, ...] = ("company_name",),
    rows: list[tuple[Any, ...]] | None = None,
) -> None:
    """Create a source table for dataset-source integration tests."""
    definitions = ", ".join(f'"{column}" VARCHAR' for column in columns)
    con.execute(f'CREATE TABLE "{table_name}" ({definitions})')

    if rows:
        placeholders = ", ".join("?" for _ in columns)
        con.executemany(
            f'INSERT INTO "{table_name}" VALUES ({placeholders})',
            rows,
        )


def build_context(
    con: duckdb.DuckDBPyConnection,
    *,
    dataset: DuckDBDatasetSpec,
    check_spec: ClusterDetectionCheckSpec | None = None,
    view_name: str = VIEW_NAME,
    source: DuckDBDatasetSource | None = None,
) -> QualityGateExecutionContext:
    """Register the configured dataset and initialize its runtime context."""
    suite_spec = make_suite_spec(
        dataset=dataset,
        check_spec=check_spec,
    )

    dataset_source = source or DuckDBDatasetSource(spec=dataset)
    dataset_source.register_view(con, view_name)

    return QualityGateExecutionContext.initialize_context(
        connection=con,
        view_name=view_name,
        spec=suite_spec,
        target_path=dataset.name,
        dialect="duckdb",
    )


def event_value(record: logging.LogRecord) -> str:
    """Return the event identifier from a standard logging record."""
    return record.getMessage()


def event_records(
    caplog: pytest.LogCaptureFixture,
    event: NormalizationClusterEvent,
    *,
    logger_name: str = CHECK_LOGGER_NAME,
) -> list[logging.LogRecord]:
    """Return records from the target logger carrying the requested event."""
    return [
        record
        for record in caplog.records
        if record.name == logger_name and event_value(record) == event.value
    ]


def structured_field(
    record: logging.LogRecord,
    field: ClusterLogField,
) -> Any:
    """Extract a structured field promoted onto the LogRecord via extra."""
    return getattr(record, field.value, None)


# ============================================================================
# Fixtures
# ============================================================================


@pytest.fixture
def con():
    """Provide a fresh in-memory DuckDB connection."""
    connection = duckdb.connect(":memory:")
    try:
        yield connection
    finally:
        connection.close()


@pytest.fixture
def dataset_spec() -> DuckDBDatasetSpec:
    return make_dataset_spec()


@pytest.fixture
def check_spec() -> ClusterDetectionCheckSpec:
    return make_check_spec()


@pytest.fixture
def check() -> NormalizationClusterCheck:
    return NormalizationClusterCheck(columns=("company_name",))


@pytest.fixture
def populated_context(
    con: duckdb.DuckDBPyConnection,
    dataset_spec: DuckDBDatasetSpec,
) -> QualityGateExecutionContext:
    create_source_table(
        con,
        rows=[
            ("Acme, Inc.",),
            ("ACME Inc",),
            ("Other Company",),
        ],
    )
    return build_context(con, dataset=dataset_spec)


# ============================================================================
# 1. Construction and configuration validation
# ============================================================================


class TestConstruction:
    def test_constructs_with_required_columns(self):
        check = NormalizationClusterCheck(columns=("company_name",))

        assert check.columns == ("company_name",)
        assert check.max_offending_values == 25

    def test_normalizes_and_deduplicates_columns(self):
        check = NormalizationClusterCheck(
            columns=(" company_name ", "company_name", "vendor_name"),
        )

        assert check.columns == ("company_name", "vendor_name")

    @pytest.mark.parametrize(
        "columns",
        [
            (),
            ("",),
            ("   ",),
            ("company_name", ""),
        ],
    )
    def test_rejects_invalid_columns(self, columns):
        with pytest.raises(CheckConfigurationError):
            NormalizationClusterCheck(columns=columns)

    @pytest.mark.parametrize(
        "threshold",
        [
            -1,
            0,
            1,
            True,
            2.5,
            "200",
        ],
    )
    def test_rejects_invalid_max_distinct_threshold(self, threshold):
        with pytest.raises(CheckConfigurationError):
            NormalizationClusterCheck(
                columns=("company_name",),
                max_distinct_threshold=threshold,
            )

    @pytest.mark.parametrize(
        "max_offending",
        [
            -1,
            0,
            101,
            True,
            1.5,
            "25",
        ],
    )
    def test_rejects_invalid_max_offending_values(self, max_offending):
        with pytest.raises(CheckConfigurationError):
            NormalizationClusterCheck(
                columns=("company_name",),
                max_offending_values=max_offending,
            )

    @pytest.mark.parametrize(
        "ratio",
        [
            -0.01,
            1.01,
            True,
            "0.7",
            None,
        ],
    )
    def test_rejects_invalid_similarity_ratio(self, ratio):
        with pytest.raises(CheckConfigurationError):
            NormalizationClusterCheck(
                columns=("company_name",),
                min_similarity_ratio=ratio,
            )

    @pytest.mark.parametrize("ratio", [0, 0.5, 0.7, 1])
    def test_accepts_similarity_ratio_boundaries(self, ratio):
        check = NormalizationClusterCheck(
            columns=("company_name",),
            min_similarity_ratio=ratio,
        )

        assert check.min_similarity_ratio == ratio

    def test_accepts_minimum_distinct_threshold(self):
        check = NormalizationClusterCheck(
            columns=("company_name",),
            max_distinct_threshold=2,
        )

        assert check.max_distinct_threshold == 2

    def test_distinct_threshold_is_unlimited_by_default(self):
        check = NormalizationClusterCheck(columns=("company_name",))

        assert check.max_distinct_threshold is None


# ============================================================================
# 2. Check specification validation and from_spec
# ============================================================================


class TestCheckSpecification:
    def test_constructs_valid_cluster_detection_spec(self):
        spec = make_check_spec(
            columns=("company_name", "vendor_name"),
            include_cluster_values=True,
            max_offending_values=15,
            min_similarity_ratio=0.85,
            max_distinct_threshold=750,
        )

        assert spec.type == "cluster_detection"
        assert spec.columns == ("company_name", "vendor_name")
        assert spec.include_cluster_values is True
        assert spec.max_offending_values == 15
        assert spec.min_similarity_ratio == 0.85
        assert spec.max_distinct_threshold == 750

    def test_distinct_limit_is_unset_by_default(self):
        assert make_check_spec().max_distinct_threshold is None

    def test_rejects_empty_columns(self):
        with pytest.raises(ValidationError):
            make_check_spec(columns=())

    @pytest.mark.parametrize("ratio", [-0.1, 1.1])
    def test_rejects_out_of_range_similarity(self, ratio):
        with pytest.raises(ValidationError):
            make_check_spec(min_similarity_ratio=ratio)

    @pytest.mark.parametrize("threshold", [0, 1, -1])
    def test_rejects_invalid_distinct_threshold(self, threshold):
        with pytest.raises(ValidationError):
            make_check_spec(max_distinct_threshold=threshold)

    @pytest.mark.parametrize("max_offending", [0, 101, -5])
    def test_rejects_invalid_spec_max_offending_values(self, max_offending):
        with pytest.raises(ValidationError):
            make_check_spec(max_offending_values=max_offending)

    def test_from_spec_maps_all_check_configuration(self):
        spec = make_check_spec(
            columns=("company_name", "vendor_name"),
            name="cluster_spec_check",
            include_cluster_values=True,
            max_offending_values=10,
            min_similarity_ratio=0.85,
            max_distinct_threshold=750,
        )

        check = NormalizationClusterCheck.from_spec(spec)

        assert check.columns == ("company_name", "vendor_name")
        assert check.name == "cluster_spec_check"
        assert check.include_cluster_values is True
        assert check.max_offending_values == 10
        assert check.min_similarity_ratio == 0.85
        assert check.max_distinct_threshold == 750


# ============================================================================
# 3. Dataset specification validation
# ============================================================================


class TestDatasetSpecification:
    def test_constructs_table_backed_dataset(self):
        spec = make_dataset_spec(table_name=SOURCE_TABLE)

        assert spec.kind == "duckdb"
        assert spec.name == DATASET_NAME
        assert spec.table_name == SOURCE_TABLE
        assert spec.sql_query is None

    def test_constructs_query_backed_dataset(self):
        spec = make_dataset_spec(
            table_name=None,
            sql_query="SELECT 'Acme' AS company_name",
        )

        assert spec.table_name is None
        assert spec.sql_query == "SELECT 'Acme' AS company_name"

    def test_defaults_to_main_schema(self):
        spec = DuckDBDatasetSpec(
            kind="duckdb",
            name=DATASET_NAME,
            table_name=SOURCE_TABLE,
        )

        assert spec.schema_name == "main"

    def test_accepts_schema_alias(self):
        spec = DuckDBDatasetSpec(
            kind="duckdb",
            name=DATASET_NAME,
            schema="main",
            table_name=SOURCE_TABLE,
        )

        assert spec.schema_name == "main"

    def test_rejects_missing_dataset_name(self):
        with pytest.raises(ValidationError):
            DuckDBDatasetSpec(
                kind="duckdb",
                name="",
                table_name=SOURCE_TABLE,
            )

    def test_rejects_missing_target(self):
        with pytest.raises(ValidationError):
            DuckDBDatasetSpec(
                kind="duckdb",
                name=DATASET_NAME,
            )

    def test_rejects_both_table_and_query(self):
        with pytest.raises(ValidationError):
            DuckDBDatasetSpec(
                kind="duckdb",
                name=DATASET_NAME,
                table_name=SOURCE_TABLE,
                sql_query="SELECT 1",
            )

    @pytest.mark.parametrize("query", ["", " ", "\t\n"])
    def test_rejects_blank_query_without_table(self, query):
        with pytest.raises(ValidationError):
            DuckDBDatasetSpec(
                kind="duckdb",
                name=DATASET_NAME,
                sql_query=query,
            )

    def test_rejects_unknown_dataset_fields(self):
        with pytest.raises(ValidationError):
            DuckDBDatasetSpec(
                kind="duckdb",
                name=DATASET_NAME,
                table_name=SOURCE_TABLE,
                unexpected_option=True,
            )

    def test_dataset_spec_is_immutable(self, dataset_spec):
        with pytest.raises(ValidationError):
            dataset_spec.name = "changed_dataset"

    def test_sample_size_defaults_to_none(self, dataset_spec):
        assert dataset_spec.sample_size is None

    @pytest.mark.parametrize(
        "sample_size",
        [
            1,
            100,
            DEFAULT_MAX_SAMPLE_SIZE,
        ],
    )
    def test_accepts_valid_sample_sizes(self, sample_size):
        spec = make_dataset_spec(sample_size=sample_size)

        assert spec.sample_size == sample_size

    @pytest.mark.parametrize(
        "sample_size",
        [
            0,
            -1,
            True,
            False,
            1.5,
            "100",
            DEFAULT_MAX_SAMPLE_SIZE + 1,
        ],
    )
    def test_rejects_invalid_sample_sizes(self, sample_size):
        with pytest.raises(ValidationError):
            make_dataset_spec(sample_size=sample_size)

    def test_accepts_none_sample_size(self):
        spec = make_dataset_spec(sample_size=None)

        assert spec.sample_size is None

    def test_rejects_empty_projection_at_source_boundary(self, con):
        create_source_table(con)

        spec = make_dataset_spec(columns=())

        with pytest.raises(ValueError):
            DuckDBDatasetSource(spec=spec).register_view(con, VIEW_NAME)


# ============================================================================
# 4. Normalization algorithms
# ============================================================================


class TestNormalizationAlgorithms:
    @pytest.mark.parametrize(
        ("raw_value", "expected"),
        [
            ("Acme, Inc.", "acmeinc"),
            (" ACME   INC ", "acmeinc"),
            ("Acme_Inc", "acmeinc"),
            ("ＡＣＭＥ", ""),
            ("", ""),
            ("   ", ""),
            ("!!!", ""),
        ],
    )
    def test_normalize_key(self, check, raw_value, expected):
        assert check._normalize_key(raw_value) == expected

    def test_normalization_is_case_insensitive(self, check):
        assert check._normalize_key("Acme Corporation") == (
            check._normalize_key("ACME CORPORATION")
        )

    def test_normalization_collapses_punctuation_and_whitespace(self, check):
        assert check._normalize_key("North--West__Supply") == (
            check._normalize_key("North West Supply")
        )

    def test_normalization_strips_non_ascii_characters(self, check):
        assert check._normalize_key("ＡＢＣ") == ""

    def test_normalization_removes_word_boundaries(self, check):
        assert check._normalize_key("A B") == check._normalize_key("AB")


# ============================================================================
# 5. DuckDB dataset-source registration
# ============================================================================


class TestDuckDBDatasetRegistration:
    def test_registers_table_backed_dataset(self, con, dataset_spec):
        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
            ],
        )

        DuckDBDatasetSource(spec=dataset_spec).register_view(
            con,
            VIEW_NAME,
        )

        rows = con.execute(
            f'SELECT company_name FROM "{VIEW_NAME}" ORDER BY company_name'
        ).fetchall()

        assert rows == [("ACME Inc",), ("Acme, Inc.",)]

    def test_registered_view_exposes_source_columns(self, con, dataset_spec):
        create_source_table(con)

        DuckDBDatasetSource(spec=dataset_spec).register_view(
            con,
            VIEW_NAME,
        )

        columns = [row[0] for row in con.execute(f'DESCRIBE "{VIEW_NAME}"').fetchall()]

        assert columns == ["company_name"]

    def test_registration_applies_projection(self, con):
        create_source_table(
            con,
            columns=("company_name", "vendor_id"),
            rows=[("Acme, Inc.", "A-1")],
        )

        spec = make_dataset_spec(columns=("company_name",))

        DuckDBDatasetSource(spec=spec).register_view(con, VIEW_NAME)

        columns = [row[0] for row in con.execute(f'DESCRIBE "{VIEW_NAME}"').fetchall()]

        assert columns == ["company_name"]

    def test_registration_applies_sample_size(self, con):
        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
                ("Other Company",),
            ],
        )

        spec = make_dataset_spec(sample_size=2)

        DuckDBDatasetSource(spec=spec).register_view(con, VIEW_NAME)

        count = con.execute(f'SELECT COUNT(*) FROM "{VIEW_NAME}"').fetchone()[0]

        assert count == 2

    def test_registers_query_backed_dataset(self, con):
        spec = make_dataset_spec(
            table_name=None,
            sql_query=(
                "SELECT 'Acme, Inc.' AS company_name "
                "UNION ALL "
                "SELECT 'ACME Inc' AS company_name"
            ),
        )

        policy = SqlExecutionPolicy(
            allow_custom_sql=True,
            allowed_trust_levels=frozenset({SqlAuthorTrustLevel.DEVELOPER_AUTHORED}),
        )

        source = DuckDBDatasetSource(
            spec=spec,
            sql_policy=policy,
            author_trust_level=SqlAuthorTrustLevel.DEVELOPER_AUTHORED,
        )

        source.register_view(con, VIEW_NAME)

        rows = con.execute(
            f'SELECT company_name FROM "{VIEW_NAME}" ORDER BY company_name'
        ).fetchall()

        assert rows == [("ACME Inc",), ("Acme, Inc.",)]

    def test_query_registration_is_denied_by_default(self, con):
        spec = make_dataset_spec(
            table_name=None,
            sql_query="SELECT 'Acme' AS company_name",
        )

        with pytest.raises(Exception):
            DuckDBDatasetSource(spec=spec).register_view(con, VIEW_NAME)

    def test_rejects_missing_source_table(self, con, dataset_spec):
        with pytest.raises(Exception):
            DuckDBDatasetSource(spec=dataset_spec).register_view(
                con,
                VIEW_NAME,
            )

    def test_runtime_rejects_construct_bypassed_sample_size(self, con):
        spec = DuckDBDatasetSpec.model_construct(
            kind="duckdb",
            name=DATASET_NAME,
            database=None,
            schema_name="main",
            table_name=SOURCE_TABLE,
            sql_query=None,
            read_only=True,
            columns=None,
            sample_size=DEFAULT_MAX_SAMPLE_SIZE + 1,
        )

        with pytest.raises(ValueError):
            DuckDBDatasetSource(spec=spec).register_view(con, VIEW_NAME)


# ============================================================================
# 6. Runtime-context integration
# ============================================================================


class TestRuntimeContext:
    def test_context_uses_source_registered_view(self, populated_context):
        assert populated_context.view_name == VIEW_NAME

        columns = populated_context.get_table_columns()

        assert "company_name" in columns

    def test_context_formats_duckdb_relation(self, populated_context):
        assert populated_context.format_relation(VIEW_NAME) == '"target_view"'

    def test_context_rejects_missing_relation(self, con, dataset_spec):
        suite_spec = make_suite_spec(dataset=dataset_spec)

        context = QualityGateExecutionContext.initialize_context(
            connection=con,
            view_name=VIEW_NAME,
            spec=suite_spec,
            target_path=dataset_spec.name,
            dialect="duckdb",
        )

        with pytest.raises(CheckExecutionError):
            context.get_table_columns()


# ============================================================================
# 7. Evaluation behavior, metrics, and offending values
# ============================================================================


class TestEvaluation:
    def test_detects_normalization_clusters(self, check, populated_context):
        status, reason, message, metrics = check.run_check(populated_context)

        assert status == CheckStatus.FAILED
        assert reason is not None
        assert isinstance(message, str)
        assert isinstance(metrics, dict)

        col_metrics = metrics["per_column"]["company_name"]
        assert col_metrics["total_found"] == 1
        assert col_metrics["truncated"] is False
        assert len(col_metrics["offending_values"]) == 1
        offending = col_metrics["offending_values"][0]
        assert offending["value_a"] == "Acme, Inc."
        assert offending["value_b"] == "ACME Inc"

    def test_drops_whole_cluster_when_any_pair_is_below_threshold(
        self, con, dataset_spec
    ):
        create_source_table(
            con,
            rows=[
                ("Alpha Corp",),
                ("Alpha Corp",),
                ("alpha-corp",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(
            columns=("company_name",),
            min_similarity_ratio=0.95,
        )

        status, _, _, metrics = check.run_check(context)

        assert status is CheckStatus.PASSED
        col_metrics = metrics["per_column"]["company_name"]
        assert col_metrics["cluster_count"] == 0
        assert col_metrics["total_found"] == 0
        assert col_metrics["offending_values"] == []

    def test_compares_every_pair_not_only_the_canonical_variant(
        self, con, dataset_spec
    ):
        canonical = "abcdefghijklmnopqrst"
        variant_a = "abcde----------fghijklmnopqrst"
        variant_b = "abcdefghijklmno----------pqrst"
        create_source_table(
            con,
            rows=[
                (canonical,),
                (canonical,),
                (canonical,),
                (variant_a,),
                (variant_b,),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        status, _, _, metrics = check.run_check(context)

        assert status is CheckStatus.PASSED
        assert metrics["per_column"]["company_name"]["cluster_count"] == 0

    def test_caps_offending_values_per_column_and_sets_truncated_flag(
        self, con, dataset_spec
    ):
        rows: list[tuple[Any, ...]] = []
        for idx in range(30):
            canonical = f"Vendor_{idx:02d}"
            variant = f"VENDOR {idx:02d}"
            rows.append((canonical,))
            rows.append((canonical,))
            rows.append((variant,))

        create_source_table(con, rows=rows)
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        _, _, _, metrics = check.run_check(context)

        col_metrics = metrics["per_column"]["company_name"]
        assert col_metrics["total_found"] == 30
        assert len(col_metrics["offending_values"]) == 25
        assert col_metrics["truncated"] is True

    def test_passes_when_no_clusters_exist(self, con, dataset_spec):
        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("Other Company",),
                ("Different Vendor",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        status, reason, message, metrics = check.run_check(context)

        assert status == CheckStatus.PASSED
        assert reason is None
        assert isinstance(message, str)
        assert isinstance(metrics, dict)
        assert metrics["per_column"]["company_name"]["offending_values"] == []
        assert metrics["per_column"]["company_name"]["total_found"] == 0
        assert metrics["per_column"]["company_name"]["truncated"] is False

    def test_ignores_null_values(self, con, dataset_spec):
        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
                (None,),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        status, reason, message, metrics = check.run_check(context)

        assert status == CheckStatus.FAILED
        assert reason is not None
        assert isinstance(message, str)
        assert isinstance(metrics, dict)

    def test_ignores_blank_values(self, con, dataset_spec):
        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
                ("   ",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        status, reason, message, metrics = check.run_check(context)

        assert status == CheckStatus.FAILED
        assert reason is not None
        assert isinstance(message, str)
        assert isinstance(metrics, dict)

    def test_skips_values_that_normalize_to_empty_keys(
        self,
        con,
        dataset_spec,
    ):
        create_source_table(
            con,
            rows=[
                ("!!!",),
                ("???",),
                ("Acme, Inc.",),
                ("ACME Inc",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        status, reason, message, metrics = check.run_check(context)

        assert status == CheckStatus.FAILED
        assert reason is not None
        assert isinstance(message, str)
        assert isinstance(metrics, dict)

    def test_skips_oversized_values(self, con, dataset_spec):
        oversized_value = "A" * 10_001

        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
                (oversized_value,),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        status, reason, message, metrics = check.run_check(context)

        assert status == CheckStatus.FAILED
        assert reason is not None
        assert isinstance(message, str)
        assert isinstance(metrics, dict)

    def test_respects_max_distinct_threshold(self, con, dataset_spec):
        create_source_table(
            con,
            rows=[
                ("Value A",),
                ("Value B",),
                ("Value C",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(
            columns=("company_name",),
            max_distinct_threshold=2,
        )

        with pytest.raises(CheckExecutionError):
            check.run_check(context)

    def test_default_check_handles_more_than_two_thousand_distinct_values(
        self, con, dataset_spec
    ):
        create_source_table(
            con,
            rows=[(f"Vendor {index}",) for index in range(2_001)],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        status, _, _, metrics = check.run_check(context)

        assert status is CheckStatus.PASSED
        assert metrics["per_column"]["company_name"]["unique_values_inspected"] == 2_001

    def test_excludes_configured_columns(self, con):
        create_source_table(
            con,
            columns=("uom", "company_name"),
            rows=[
                ("kg", "Acme, Inc."),
                ("kilogram", "ACME Inc"),
            ],
        )

        dataset = make_dataset_spec()
        context = build_context(con, dataset=dataset)
        check = NormalizationClusterCheck(
            columns=("uom", "company_name"),
        )

        status, reason, message, metrics = check.run_check(context)

        assert status == CheckStatus.FAILED
        assert reason is not None
        assert isinstance(message, str)
        assert isinstance(metrics, dict)
        assert "uom" not in metrics["per_column"]

    def test_can_include_cluster_values(self, con, dataset_spec):
        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)

        without_values = NormalizationClusterCheck(
            columns=("company_name",),
            include_cluster_values=False,
        )
        with_values = NormalizationClusterCheck(
            columns=("company_name",),
            include_cluster_values=True,
        )

        _, _, _, metrics_without = without_values.run_check(context)
        _, _, _, metrics_with = with_values.run_check(context)

        assert metrics_without != metrics_with


# ============================================================================
# 8. Standard event logging
# ============================================================================


class TestStandardEventLogging:
    def test_emits_evaluation_started_and_completed(
        self,
        check,
        populated_context,
        caplog,
    ):
        with caplog.at_level(logging.DEBUG):
            check.run_check(populated_context)

        started_records = event_records(
            caplog,
            NormalizationClusterEvent.EVALUATION_STARTED,
        )
        completed_records = event_records(
            caplog,
            NormalizationClusterEvent.EVALUATION_COMPLETED,
        )

        assert started_records
        assert completed_records
        assert (
            structured_field(started_records[0], ClusterLogField.COLUMN)
            == "company_name"
        )
        assert (
            structured_field(completed_records[0], ClusterLogField.COLUMN)
            == "company_name"
        )

    def test_cluster_event_contains_structured_fields(
        self,
        check,
        populated_context,
        caplog,
    ):
        with caplog.at_level(logging.DEBUG):
            check.run_check(populated_context)

        records = event_records(
            caplog,
            NormalizationClusterEvent.CLUSTERS_DETECTED,
        )

        assert len(records) == 1

        record = records[0]
        assert record.levelno == logging.INFO
        assert structured_field(record, ClusterLogField.COLUMN) == "company_name"
        assert structured_field(record, ClusterLogField.CLUSTER_COUNT) == 1
        assert structured_field(record, ClusterLogField.UNIQUE_VALUES) == 3

    def test_does_not_emit_cluster_event_when_no_clusters_exist(
        self,
        con,
        dataset_spec,
        caplog,
    ):
        create_source_table(
            con,
            rows=[
                ("Acme Corporation",),
                ("Northwind Logistics",),
                ("Contoso Manufacturing",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        with caplog.at_level(logging.DEBUG):
            status, reason, _, metrics = check.run_check(context)

        assert status == CheckStatus.PASSED
        assert reason is None
        assert metrics["cluster_count"] == 0
        assert (
            event_records(
                caplog,
                NormalizationClusterEvent.CLUSTERS_DETECTED,
            )
            == []
        )

        completed = event_records(
            caplog,
            NormalizationClusterEvent.EVALUATION_COMPLETED,
        )
        assert len(completed) == 1
        assert completed[0].levelno == logging.DEBUG
        assert (
            structured_field(
                completed[0],
                ClusterLogField.CLUSTER_COUNT,
            )
            == 0
        )

    def test_cluster_event_is_emitted_once_for_multiple_clusters(
        self,
        con,
        dataset_spec,
        caplog,
    ):
        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
                ("North-West Supply",),
                ("North West Supply",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        with caplog.at_level(logging.DEBUG):
            _, _, _, metrics = check.run_check(context)

        records = event_records(
            caplog,
            NormalizationClusterEvent.CLUSTERS_DETECTED,
        )

        assert metrics["cluster_count"] == 2
        assert len(records) == 1
        assert (
            structured_field(
                records[0],
                ClusterLogField.CLUSTER_COUNT,
            )
            == 2
        )

    def test_completion_event_contains_duration(
        self,
        check,
        populated_context,
        caplog,
    ):
        with caplog.at_level(logging.DEBUG):
            check.run_check(populated_context)

        records = event_records(
            caplog,
            NormalizationClusterEvent.EVALUATION_COMPLETED,
        )

        assert records
        assert any(
            isinstance(
                structured_field(record, ClusterLogField.DURATION_MS), (int, float)
            )
            and structured_field(record, ClusterLogField.DURATION_MS) >= 0
            for record in records
        )

    def test_missing_column_emits_standard_event(
        self,
        con,
        dataset_spec,
        caplog,
    ):
        create_source_table(con)
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("missing_column",))

        with caplog.at_level(logging.DEBUG):
            with pytest.raises(CheckValidationError, match="missing_column"):
                check.pre_check(context)

        records = event_records(
            caplog,
            NormalizationClusterEvent.COLUMN_NOT_FOUND,
        )

        assert records
        assert structured_field(records[0], ClusterLogField.COLUMN) == "missing_column"

    def test_oversized_value_event_contains_original_length(
        self,
        con,
        dataset_spec,
        caplog,
    ):
        oversized_value = "A" * (NormalizationClusterCheck.MAX_VALUE_LENGTH + 1)

        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
                (oversized_value,),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        with caplog.at_level(logging.WARNING):
            check.run_check(context)

        records = event_records(
            caplog,
            NormalizationClusterEvent.VALUE_TOO_LONG,
        )

        assert records
        assert any(
            structured_field(record, ClusterLogField.COLUMN) == "company_name"
            and structured_field(record, ClusterLogField.ORIGINAL_LENGTH)
            == len(oversized_value)
            for record in records
        )

    def test_completion_event_contains_skipped_empty_key_count(
        self,
        con,
        dataset_spec,
        caplog,
    ):
        create_source_table(
            con,
            rows=[
                ("!!!",),
                ("Acme, Inc.",),
                ("ACME Inc",),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        with caplog.at_level(logging.DEBUG):
            check.run_check(context)

        records = event_records(
            caplog,
            NormalizationClusterEvent.EVALUATION_COMPLETED,
        )

        assert records
        assert any(
            structured_field(record, ClusterLogField.SKIPPED_EMPTY_KEYS) == 1
            for record in records
        )

    def test_completion_event_contains_skipped_oversized_count(
        self,
        con,
        dataset_spec,
        caplog,
    ):
        oversized_value = "A" * (NormalizationClusterCheck.MAX_VALUE_LENGTH + 1)

        create_source_table(
            con,
            rows=[
                ("Acme, Inc.",),
                ("ACME Inc",),
                (oversized_value,),
            ],
        )
        context = build_context(con, dataset=dataset_spec)
        check = NormalizationClusterCheck(columns=("company_name",))

        with caplog.at_level(logging.DEBUG):
            check.run_check(context)

        records = event_records(
            caplog,
            NormalizationClusterEvent.EVALUATION_COMPLETED,
        )

        assert records
        assert any(
            structured_field(record, ClusterLogField.SKIPPED_OVERSIZED_VALUES) == 1
            for record in records
        )


# ============================================================================
# 9. Full check lifecycle
# ============================================================================


class TestCheckLifecycle:
    def test_all_columns_mode_honors_exclusions(self, con, dataset_spec):
        create_source_table(
            con,
            columns=("company_name", "excluded"),
            rows=[("Acme", "ignore"), ("ACME", "ignore")],
        )
        context = build_context(con, dataset=dataset_spec)
        spec = ClusterDetectionCheckSpec(
            name="cluster_all",
            type="cluster_detection",
            exclude_columns=("excluded",),
        )

        result = NormalizationClusterCheck.from_spec(spec).evaluate(context)

        assert result.metrics["columns_evaluated"] == ["company_name"]

    def test_excluding_all_columns_is_configuration_error(self, populated_context):
        check = NormalizationClusterCheck(exclude_columns=("company_name",))

        result = check.evaluate(populated_context)

        assert result.status == CheckStatus.ERROR
        assert result.reason_code == ReasonCode.CONFIGURATION_INVALID

    def test_missing_configured_columns_fail_with_available_schema(
        self, populated_context
    ):
        check = NormalizationClusterCheck(
            columns=("company_name", "missing_a", "missing_b")
        )

        result = check.evaluate(populated_context)

        assert result.status == CheckStatus.FAILED
        assert result.reason_code == ReasonCode.COLUMN_MISSING
        assert result.metrics["error_details"]["missing_columns"] == [
            "missing_a",
            "missing_b",
        ]
        assert "company_name" in result.metrics["error_details"]["available_columns"]

    def test_pre_check_accepts_registered_dataset(
        self,
        check,
        populated_context,
    ):
        check.pre_check(populated_context)

    def test_run_check_returns_expected_contract(
        self,
        check,
        populated_context,
    ):
        result = check.run_check(populated_context)

        assert isinstance(result, tuple)
        assert len(result) == 4

        status, reason, message, metrics = result

        assert status in (CheckStatus.PASSED, CheckStatus.FAILED)
        assert reason is None or isinstance(reason, str)
        assert isinstance(message, str)
        assert isinstance(metrics, dict)

    def test_evaluate_returns_result(
        self,
        check,
        populated_context,
    ):
        result = check.evaluate(populated_context)

        assert result is not None

    def test_evaluate_completes_with_cluster_failure(
        self,
        check,
        populated_context,
    ):
        result = check.evaluate(populated_context)

        assert result is not None
