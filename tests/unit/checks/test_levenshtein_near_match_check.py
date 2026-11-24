"""Unit tests for the Levenshtein near-match data quality check."""

from __future__ import annotations

from typing import Any
from unittest.mock import MagicMock

import pandas as pd
import pytest

from datapulse.checks.levenshtein_near_match import (
    LevenshteinNearMatchCheck,
    lev_distance,
)
from datapulse.core.check_exceptions import CheckConfigurationError
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.events import LevenshteinNearMatchEvent
from datapulse.spec.specifications import LevenshteinNearMatchCheckSpec
from tests.unit.check_test_support import assert_check_outcome


def _sql_context(
    *,
    columns: set[str] | None = None,
    values: list[Any] | None = None,
    relation_sql: str = '"public"."items"',
) -> MagicMock:
    """Build a mock QualityGateExecutionContext backed by SQL helpers."""
    ctx = MagicMock()
    ctx.get_table_columns.return_value = (
        columns
        if columns is not None
        else {"val", "city", "code", "txt", "id_str", "ch", "name"}
    )
    ctx.format_relation.return_value = relation_sql
    rows = values if values is not None else []
    ctx.execute_sql_query.return_value = pd.DataFrame({"val": rows})
    ctx.get_in_memory_dataframe.side_effect = AssertionError(
        "SQL pushdown check should not call get_in_memory_dataframe()."
    )
    return ctx


# ---------------------------------------------------------------------------
# lev_distance unit tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ("", "", 0),
        ("abc", "abc", 0),
        ("", "abc", 3),
        ("abc", "", 3),
        ("kitten", "sitting", 3),
        ("flaw", "lawn", 2),
        ("ab", "abcdef", 4),
    ],
)
def test_lev_distance_exact_cases(left: str, right: str, expected: int) -> None:
    """Verify Levenshtein distance for symmetric exact-case inputs."""
    assert lev_distance(left, right) == expected


# ---------------------------------------------------------------------------
# Initialization & from_spec
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_col", ["", "   ", "\t\n"])
def test_init_rejects_empty_or_whitespace_column(bad_col: str) -> None:
    """Reject an empty or whitespace-only evaluation column name."""
    with pytest.raises(
        CheckConfigurationError, match="Evaluation column name cannot be empty"
    ):
        LevenshteinNearMatchCheck(column=bad_col, reference_values=("alpha",))


def test_from_spec_maps_all_supported_fields() -> None:
    """Verify LevenshteinNearMatchCheckSpec fields map cleanly to the check."""
    spec = LevenshteinNearMatchCheckSpec(
        name="sku_typo_check",
        type="levenshtein_match",
        severity=Severity.WARNING,
        column="sku",
        reference_values=("WIDGET-A", "WIDGET-B"),
        max_distance=2,
        max_violation_ratio=0.25,
    )
    check = LevenshteinNearMatchCheck.from_spec(spec)

    assert check.name == "sku_typo_check"
    assert check.severity == Severity.WARNING
    assert check.column == "sku"
    assert check.reference_values == ("WIDGET-A", "WIDGET-B")
    assert check.max_distance == 2
    assert check.max_violation_ratio == 0.25


def test_from_spec_rejects_unexpected_runtime_deps() -> None:
    """Reject unexpected keyword arguments passed via runtime_deps."""
    spec = LevenshteinNearMatchCheckSpec(
        name="sku_typo_check",
        type="levenshtein_match",
        column="sku",
        reference_values=("WIDGET-A",),
    )
    with pytest.raises(TypeError, match="unexpected runtime_deps"):
        LevenshteinNearMatchCheck.from_spec(spec, extra_dep="unexpected")


def test_from_spec_rejects_wrong_spec_type() -> None:
    """Reject unsupported specification objects passed to from_spec."""
    with pytest.raises(TypeError, match="expects LevenshteinNearMatchCheckSpec"):
        LevenshteinNearMatchCheck.from_spec(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# pre_check validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad_refs", [(), ("", "   ")])
def test_pre_check_empty_reference_values_raises_config_error(
    bad_refs: tuple[str, ...],
) -> None:
    """Reject reference_values with no non-empty entries during pre-check."""
    check = LevenshteinNearMatchCheck(column="col", reference_values=bad_refs)
    ctx = _sql_context(columns={"col"})

    with pytest.raises(CheckConfigurationError, match="reference_values"):
        check.pre_check(ctx)


def test_pre_check_missing_column_raises_key_error() -> None:
    """Raise a KeyError when the evaluation column is absent from relation metadata."""
    check = LevenshteinNearMatchCheck(column="missing_col", reference_values=("alpha",))
    ctx = _sql_context(columns={"present_col"})

    with pytest.raises(KeyError, match="missing_col"):
        check.pre_check(ctx)


@pytest.mark.parametrize("bad_distance", [0, -1, True, "1", 1.5])
def test_pre_check_invalid_max_distance_raises_config_error(
    bad_distance: Any,
) -> None:
    """Reject invalid max_distance values during pre-check."""
    check = LevenshteinNearMatchCheck(
        column="col", reference_values=("alpha",), max_distance=bad_distance
    )
    ctx = _sql_context(columns={"col"})

    with pytest.raises(
        CheckConfigurationError, match="max_distance must be a positive integer"
    ):
        check.pre_check(ctx)


@pytest.mark.parametrize("bad_ratio", [-0.1, 1.1, True, "0.5"])
def test_pre_check_invalid_max_violation_ratio_raises_config_error(
    bad_ratio: Any,
) -> None:
    """Reject max_violation_ratio values outside [0.0, 1.0]."""
    check = LevenshteinNearMatchCheck(
        column="col",
        reference_values=("alpha",),
        max_violation_ratio=bad_ratio,
    )
    ctx = _sql_context(columns={"col"})

    with pytest.raises(
        CheckConfigurationError,
        match="max_violation_ratio must be between 0.0 and 1.0",
    ):
        check.pre_check(ctx)


@pytest.mark.parametrize("bad_threshold", [1, 0, -5, True, "10", 2.5])
def test_pre_check_invalid_max_distinct_threshold_raises_config_error(
    bad_threshold: Any,
) -> None:
    """Reject distinct-value thresholds that are not integers greater than one."""
    check = LevenshteinNearMatchCheck(
        column="col",
        reference_values=("alpha",),
        max_distinct_threshold=bad_threshold,
    )
    ctx = _sql_context(columns={"col"})

    with pytest.raises(
        CheckConfigurationError,
        match="max_distinct_threshold must be greater than 1",
    ):
        check.pre_check(ctx)


# ---------------------------------------------------------------------------
# run_check behavior, SQL pushdown, violation ratio, & pruning
# ---------------------------------------------------------------------------


def test_run_check_detects_near_matches_against_reference_values() -> None:
    """Detect near matches against reference values and enforce max_violation_ratio."""
    ctx = _sql_context(
        values=["Boston", " boston ", "Austin", None, "   "],
    )
    check = LevenshteinNearMatchCheck(
        column="city",
        reference_values=("Boston", "Austin"),
        max_distance=1,
        max_violation_ratio=0.0,
    )
    status, reason, message, metrics = check.run_check(ctx)

    ctx.format_relation.assert_called_once()
    ctx.execute_sql_query.assert_called_once()
    assert status == CheckStatus.FAILED
    assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    assert "1 near-match pair(s)" in message
    assert metrics["distinct_count"] == 3  # "Austin", "Boston", "boston"
    assert metrics["violating_value_count"] == 1
    assert metrics["violation_ratio"] == pytest.approx(1 / 3, abs=1e-4)
    assert metrics["pair_count"] == 1
    assert metrics["pairs"] == [
        {"source": "boston", "target": "Boston", "edit_distance": 1}
    ]


def test_run_check_passes_within_violation_ratio_threshold() -> None:
    """Pass when violation_ratio is within max_violation_ratio."""
    # 1 violating value ("alpa" -> "alpha", distance 1) out of 4 distinct values -> ratio 0.25
    ctx = _sql_context(values=["alpha", "alpa", "beta", "gamma"])
    check = LevenshteinNearMatchCheck(
        column="name",
        reference_values=("alpha", "beta", "gamma"),
        max_distance=1,
        max_violation_ratio=0.25,
    )

    status, reason, message, metrics = check.run_check(ctx)

    assert status == CheckStatus.PASSED
    assert reason is None
    assert "within threshold" in message
    assert metrics["violating_value_count"] == 1
    assert metrics["violation_ratio"] == 0.25
    assert metrics["pair_count"] == 1


def test_run_check_passes_when_no_near_matches() -> None:
    """Pass when candidate values have no typographical near-matches."""
    ctx = _sql_context(values=["Engineering", "Finance", "Marketing", "Legal"])
    check = LevenshteinNearMatchCheck(
        column="dept",
        reference_values=("Engineering", "Finance", "Marketing", "Legal"),
        max_distance=1,
    )

    status, reason, message, metrics = check.run_check(ctx)

    assert status == CheckStatus.PASSED
    assert reason is None
    assert "within threshold" in message
    assert metrics["pair_count"] == 0
    assert metrics["violation_ratio"] == 0.0


def test_run_check_skips_numeric_variants() -> None:
    """Skip numeric variants while flagging genuine typographical near-matches."""
    ctx = _sql_context(values=["INV-2", "F0O"])
    check = LevenshteinNearMatchCheck(
        column="code",
        reference_values=("INV-1", "FOO"),
        max_distance=1,
    )

    status, reason, _, metrics = check.run_check(ctx)

    assert status == CheckStatus.FAILED
    assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    assert metrics["skipped_numeric"] >= 1
    assert metrics["violating_value_count"] == 1
    assert {
        "source": "F0O",
        "target": "FOO",
        "edit_distance": 1,
    } in metrics["pairs"]


def test_run_check_prunes_length_diff_and_oversized_strings() -> None:
    """Prune comparisons with excessive length differences or value sizes."""
    long_candidate = "x" * (LevenshteinNearMatchCheck.MAX_VALUE_LENGTH + 1)
    ctx = _sql_context(values=["catalog", long_candidate])
    check = LevenshteinNearMatchCheck(
        column="txt",
        reference_values=("cat",),
        max_distance=1,
    )

    status, reason, _, metrics = check.run_check(ctx)

    assert status == CheckStatus.PASSED
    assert reason is None
    assert metrics["skipped_length"] > 0
    assert metrics["comparisons_performed"] == 0


def test_run_check_exceeds_cardinality_threshold() -> None:
    """Return an engine error when distinct values exceed the configured limit."""
    ctx = _sql_context(values=[f"item_{i}" for i in range(6)])
    check = LevenshteinNearMatchCheck(
        column="id_str",
        reference_values=("item_0",),
        max_distinct_threshold=5,
    )

    status, reason, message, metrics = check.run_check(ctx)

    assert status == CheckStatus.ERROR
    assert reason == ReasonCode.ENGINE_ERROR
    assert "Cardinality (6) exceeds limit (5)" in message
    assert metrics == {"distinct_count": 6}


def test_run_check_caps_reported_pairs_at_max_reported_pairs() -> None:
    """Cap reported pairs at MAX_REPORTED_PAIRS while retaining full pair_count."""
    candidates = [f"prefix_{i:02d}" for i in range(25)]
    refs = tuple(
        f"prefix_{i:02d}_x" for i in range(25)
    )  # each distance 2 from matching candidate
    ctx = _sql_context(values=candidates)
    check = LevenshteinNearMatchCheck(
        column="ch",
        reference_values=refs,
        max_distance=2,
        max_violation_ratio=0.0,
    )

    status, reason, _, metrics = check.run_check(ctx)

    assert status == CheckStatus.FAILED
    assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    assert metrics["pair_count"] == 25
    assert len(metrics["pairs"]) == LevenshteinNearMatchCheck.MAX_REPORTED_PAIRS


# ---------------------------------------------------------------------------
# End-to-end BaseCheck.evaluate() integration
# ---------------------------------------------------------------------------


def test_evaluate_maps_invalid_config_to_configuration_invalid() -> None:
    """Verify BaseCheck.evaluate maps pre_check CheckConfigurationError to ERROR/CONFIGURATION_INVALID."""
    check = LevenshteinNearMatchCheck(
        name="bad_config_check",
        column="name",
        reference_values=("alpha",),
        max_distance=0,
    )
    result = check.evaluate(_sql_context(columns={"name"}))

    assert_check_outcome(
        result,
        status=CheckStatus.ERROR,
        reason_code=ReasonCode.CONFIGURATION_INVALID,
    )


def test_evaluate_maps_missing_column_to_column_missing() -> None:
    """Verify BaseCheck.evaluate maps pre_check KeyError to FAILED/COLUMN_MISSING."""
    check = LevenshteinNearMatchCheck(
        name="missing_col_check",
        column="absent_col",
        reference_values=("alpha",),
    )
    result = check.evaluate(_sql_context(columns={"present_col"}))

    assert_check_outcome(
        result,
        status=CheckStatus.FAILED,
        reason_code=ReasonCode.COLUMN_MISSING,
    )


def test_evaluate_end_to_end_with_base_check(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Verify evaluation reports near-match violations and emits lifecycle events."""
    ctx = _sql_context(columns={"name"}, values=["alpa", "omega"])
    check = LevenshteinNearMatchCheck(
        name="name_check",
        column="name",
        reference_values=("alpha", "omega"),
        max_distance=1,
        max_violation_ratio=0.0,
    )

    with caplog.at_level("INFO"):
        result = check.evaluate(ctx)

    assert_check_outcome(
        result,
        status=CheckStatus.FAILED,
        reason_code=ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
    )
    assert result.metrics["pair_count"] == 1
    assert LevenshteinNearMatchEvent.EVALUATION_STARTED in caplog.text
    assert LevenshteinNearMatchEvent.EVALUATION_COMPLETED in caplog.text
