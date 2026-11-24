"""Unit tests for the Levenshtein near-match data quality check."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from datapulse.checks.levenshtein_near_match import (
    LevenshteinNearMatchCheck,
    lev_distance,
)
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.core.events import LevenshteinNearMatchEvent
from tests.unit.check_test_support import assert_check_outcome


@dataclass
class _DummySpec:
    name: str = "lev_check"
    severity: Severity = Severity.WARNING
    column: str = "val"
    max_distance: int = 1


def _context_with_df(df: pd.DataFrame) -> MagicMock:
    ctx = MagicMock()
    ctx.get_in_memory_dataframe.return_value = df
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
    with pytest.raises(ValueError, match="Evaluation column name cannot be empty"):
        LevenshteinNearMatchCheck(column=bad_col)


def test_from_spec_maps_supported_fields() -> None:
    """Verify supported specification fields map to the check."""
    # Patch LevenshteinNearMatchCheckSpec or pass a matching instance depending on spec definition
    with patch(
        "datapulse.checks.levenshtein_near_match.LevenshteinNearMatchCheckSpec",
        _DummySpec,
    ):
        spec = _DummySpec(name="sku_typo_check", severity=Severity.WARNING, column="sku", max_distance=2)
        check = LevenshteinNearMatchCheck.from_spec(spec)  # type: ignore[arg-type]

    assert check.name == "sku_typo_check"
    assert check.severity == Severity.WARNING
    assert check.column == "sku"
    assert check.max_distance == 2


def test_from_spec_rejects_wrong_spec_type() -> None:
    """Reject unsupported specification objects passed to from_spec."""
    with pytest.raises(TypeError, match="expects LevenshteinMatchCheckSpec"):
        LevenshteinNearMatchCheck.from_spec(object())  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# pre_check validation
# ---------------------------------------------------------------------------


def test_pre_check_missing_column_raises_key_error() -> None:
    """Raise a key error when the evaluation column is missing."""
    check = LevenshteinNearMatchCheck(column="missing_col")
    ctx = _context_with_df(pd.DataFrame({"present_col": ["a", "b"]}))

    with pytest.raises(KeyError, match="missing_col"):
        check.pre_check(ctx)


@pytest.mark.parametrize("bad_distance", [0, -1, True, "1", 1.5])
def test_pre_check_invalid_max_distance_raises_value_error(bad_distance: Any) -> None:
    """Reject invalid positive max-distance values during pre-check."""
    check = LevenshteinNearMatchCheck(column="col", max_distance=bad_distance)
    ctx = _context_with_df(pd.DataFrame({"col": ["a", "b"]}))

    with pytest.raises(ValueError, match="max_distance must be a positive integer"):
        check.pre_check(ctx)


@pytest.mark.parametrize("bad_threshold", [1, 0, -5, True, "10", 2.5])
def test_pre_check_invalid_max_distinct_threshold_raises_value_error(bad_threshold: Any) -> None:
    """Reject distinct-value thresholds that are not integers greater than one."""
    check = LevenshteinNearMatchCheck(column="col", max_distinct_threshold=bad_threshold)
    ctx = _context_with_df(pd.DataFrame({"col": ["a", "b"]}))

    with pytest.raises(ValueError, match="max_distinct_threshold must be greater than 1"):
        check.pre_check(ctx)


# ---------------------------------------------------------------------------
# run_check behavior & pruning
# ---------------------------------------------------------------------------


def test_run_check_detects_near_matches_and_normalizes_values() -> None:
    """Detect near matches after normalizing values and dropping blanks."""
    df = pd.DataFrame(
        {
            "city": [
                "Boston",
                " boston ",  # normalizes to "boston" -> edit distance 1 from "Boston"
                "Austin",
                "Austin",    # duplicate
                None,        # dropped
                "   ",       # whitespace-only -> dropped
            ]
        }
    )
    check = LevenshteinNearMatchCheck(column="city", max_distance=1)
    status, reason, message, metrics = check.run_check(_context_with_df(df))

    assert status == CheckStatus.FAILED
    assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    assert "1 typographical near-match" in message
    assert metrics["distinct_count"] == 3  # "Austin", "Boston", "boston"
    assert metrics["pair_count"] == 1
    assert metrics["pairs"] == [
        {"source": "Boston", "target": "boston", "edit_distance": 1}
    ]


def test_run_check_passes_when_no_near_matches() -> None:
    """Pass when the column contains no typographical near-matches."""
    df = pd.DataFrame({"dept": ["Engineering", "Finance", "Marketing", "Legal"]})
    check = LevenshteinNearMatchCheck(column="dept", max_distance=1)

    status, reason, message, metrics = check.run_check(_context_with_df(df))

    assert status == CheckStatus.PASSED
    assert reason is None
    assert "No typographical near-matches" in message
    assert metrics["pair_count"] == 0


def test_run_check_skips_numeric_variants() -> None:
    """Skip numeric variants while evaluating other near matches."""
    df = pd.DataFrame(
        {
            "code": [
                "INV-1",
                "INV-2",   # same non-numeric prefix ("INV-"), different digits -> skipped_numeric
                "FOO",
                "F0O",     # different non-numeric skeleton ("FOO" vs "FO") -> evaluated, distance 1
            ]
        }
    )
    check = LevenshteinNearMatchCheck(column="code", max_distance=1)

    status, reason, _, metrics = check.run_check(_context_with_df(df))

    assert status == CheckStatus.FAILED
    assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    assert metrics["skipped_numeric"] >= 1
    assert any(
        p["source"] == "F0O" and p["target"] == "FOO" and p["edit_distance"] == 1
        for p in metrics["pairs"]
    )


def test_run_check_prunes_length_diff_and_oversized_strings() -> None:
    """Prune comparisons with excessive length differences or value sizes."""
    long_a = "x" * (LevenshteinNearMatchCheck.MAX_VALUE_LENGTH + 1)
    long_b = "x" * (LevenshteinNearMatchCheck.MAX_VALUE_LENGTH + 2)
    df = pd.DataFrame(
        {
            "txt": [
                "cat",
                "catalog",  # length diff 4 > max_distance 1 -> skipped_length
                long_a,     # exceeds MAX_VALUE_LENGTH -> skipped_length
                long_b,
            ]
        }
    )
    check = LevenshteinNearMatchCheck(column="txt", max_distance=1)

    status, reason, _, metrics = check.run_check(_context_with_df(df))

    assert status == CheckStatus.PASSED
    assert reason is None
    assert metrics["skipped_length"] > 0
    assert metrics["comparisons_performed"] == 0


def test_run_check_exceeds_cardinality_threshold() -> None:
    """Return an engine error when distinct values exceed the configured limit."""
    df = pd.DataFrame({"id_str": [f"item_{i}" for i in range(6)]})
    check = LevenshteinNearMatchCheck(column="id_str", max_distinct_threshold=5)

    status, reason, message, metrics = check.run_check(_context_with_df(df))

    assert status == CheckStatus.ERROR
    assert reason == ReasonCode.ENGINE_ERROR
    assert "Cardinality (6) exceeds limit (5)" in message
    assert metrics == {"distinct_count": 6}


def test_run_check_caps_reported_pairs_at_20() -> None:
    """Report only the first 20 of all matching pairs while retaining the pair count."""
    # 25 distinct single-character values -> every pair has distance 1 -> 300 pairs total, capped at 20
    chars = [chr(ord("a") + i) for i in range(25)]
    df = pd.DataFrame({"ch": chars})
    check = LevenshteinNearMatchCheck(column="ch", max_distance=1)

    status, reason, _, metrics = check.run_check(_context_with_df(df))

    assert status == CheckStatus.FAILED
    assert reason == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    assert metrics["pair_count"] == 300
    assert len(metrics["pairs"]) == 20


# ---------------------------------------------------------------------------
# End-to-end BaseCheck.evaluate() integration
# ---------------------------------------------------------------------------


def test_evaluate_end_to_end_with_base_check(caplog: pytest.LogCaptureFixture) -> None:
    """Verify evaluation reports the near match and emits lifecycle events."""
    df = pd.DataFrame({"name": ["alpha", "alpa", "omega"]})
    check = LevenshteinNearMatchCheck(name="name_check", column="name", max_distance=1)

    with caplog.at_level("INFO"):
        result = check.evaluate(_context_with_df(df))

    assert_check_outcome(
        result,
        status=CheckStatus.FAILED,
        reason_code=ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
    )
    assert result.metrics["pair_count"] == 1
    assert LevenshteinNearMatchEvent.EVALUATION_STARTED in caplog.text
    assert LevenshteinNearMatchEvent.EVALUATION_COMPLETED in caplog.text
