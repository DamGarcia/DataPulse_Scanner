"""Unit tests for the Levenshtein near-match data quality evaluator."""

from __future__ import annotations

import pandas as pd

from datapulse.core.models.common import CheckStatus, ReasonCode
from datapulse.engine.evaluators.levenshtein_near_match import (
    LevenshteinEvaluator,
    evaluate_levenshtein,
)


def test_levenshtein_near_match_success() -> None:
    """Verify that typographical near-matches are successfully detected within max_distance."""
    df = pd.DataFrame(
        {
            "product_name": [
                "apple",
                "aple",  # Edit distance 1 (near-match)
                "banana",
                "banan",  # Edit distance 1 (near-match)
                "orange",
                "orange",  # Duplicate value (deduplicated)
                None,  # Null value (dropped)
            ]
        }
    )

    evaluator = LevenshteinEvaluator()
    status, reason_code, message, metrics = evaluator.run_check(
        df=df, column="product_name", max_distance=1
    )

    assert status == CheckStatus.FAILED
    assert reason_code == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    assert metrics["distinct_count"] == 5  # apple, aple, banana, banan, orange
    assert metrics["pair_count"] == 2
    assert metrics["comparisons_performed"] > 0


def test_numeric_variants_excluded() -> None:
    """Ensure that values differing only in numeric tokens are skipped."""
    df = pd.DataFrame(
        {
            "sku": [
                "BATCH-001",
                "BATCH-002",  # Numeric variant -> skipped
                "ITEM-A1",
                "ITEM-A2",  # Numeric variant -> skipped
                "CORP",
                "CRPO",  # Typographical near-match -> detected
            ]
        }
    )

    status, reason_code, message, metrics = evaluate_levenshtein(
        df=df, column="sku", max_distance=1
    )

    assert status == CheckStatus.FAILED
    assert metrics["skipped_numeric"] == 2
    assert metrics["pair_count"] == 1
    pair = metrics["pairs"][0]
    assert {pair["source"], pair["target"]} == {"CORP", "CRPO"}


def test_no_near_matches_passed() -> None:
    """Verify PASSED status is returned when all distinct values are dissimilar."""
    df = pd.DataFrame(
        {
            "category": [
                "electronics",
                "furniture",
                "apparel",
            ]
        }
    )

    status, reason_code, message, metrics = evaluate_levenshtein(
        df=df, column="category", max_distance=1
    )

    assert status == CheckStatus.PASSED
    assert reason_code is None
    assert metrics["pair_count"] == 0


def test_column_missing_error() -> None:
    """Verify ERROR status and COLUMN_MISSING reason code when column is absent."""
    df = pd.DataFrame({"existing_column": ["a", "b", "c"]})

    status, reason_code, message, metrics = evaluate_levenshtein(
        df=df, column="nonexistent_column"
    )

    assert status == CheckStatus.ERROR
    assert reason_code == ReasonCode.COLUMN_MISSING
    assert "does not exist" in message


def test_invalid_max_distance_configuration() -> None:
    """Verify error handling when max_distance configuration is invalid."""
    df = pd.DataFrame({"col": ["apple", "aple"]})

    status, reason_code, message, metrics = evaluate_levenshtein(
        df=df, column="col", max_distance=0
    )

    assert status == CheckStatus.ERROR
    assert reason_code == ReasonCode.ENGINE_ERROR
    assert "max_distance must be a positive integer" in message


def test_invalid_distinct_threshold_configuration() -> None:
    """Verify error handling when max_distinct_threshold configuration is invalid."""
    df = pd.DataFrame({"col": ["apple", "aple"]})

    status, reason_code, message, metrics = evaluate_levenshtein(
        df=df, column="col", max_distinct_threshold=1
    )

    assert status == CheckStatus.ERROR
    assert reason_code == ReasonCode.ENGINE_ERROR
    assert "max_distinct_threshold must be greater than 1" in message


def test_cardinality_threshold_exceeded() -> None:
    """Verify graceful rejection when distinct value cardinality exceeds threshold."""
    df = pd.DataFrame({"col": [f"val_{i:04d}" for i in range(50)]})

    status, reason_code, message, metrics = evaluate_levenshtein(
        df=df, column="col", max_distinct_threshold=10
    )

    assert status == CheckStatus.ERROR
    assert reason_code == ReasonCode.ENGINE_ERROR
    assert "Cardinality (50) exceeds limit (10)" in message
    assert metrics["distinct_count"] == 50
