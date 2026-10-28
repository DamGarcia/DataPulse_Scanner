import pandas as pd
import pytest
from datapulse.core.models.common import CheckStatus, ReasonCode
from datapulse.engine.evaluators.cluster import evaluate_cluster
from datapulse.engine.evaluators.cross_table import evaluate_cross_table
from datapulse.engine.evaluators.levenshtein import evaluate_levenshtein
from datapulse.engine.evaluators.pattern import evaluate_patterns


@pytest.fixture
def transactions_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "status": ["APPROVED", "PENDING", "REJECTED", "UNKNOWN_STATUS"],
            "vendor": ["Acme Corp", "acme corp", "Acme, Corp.", "Beta Ltd"],
            "sku": ["SKU-101", "SKU-102", "SKV-101", "SKU-999"],
            "desc": ["Clean item", "Bad   spaces", "Extra@Symbol!", "Trailing "],
        }
    )


def test_cross_table_detects_unapproved_values(
    transactions_df: pd.DataFrame,
) -> None:
    approved = ["APPROVED", "PENDING", "REJECTED"]
    result = evaluate_cross_table(
        transactions_df, "status", approved_values=approved
    )

    assert result.status == CheckStatus.FAILED
    assert result.reason_code == ReasonCode.UNAPPROVED_VALUE_FOUND
    assert result.metrics["unapproved_count"] == 1


def test_cluster_detects_casing_and_punctuation(
    transactions_df: pd.DataFrame,
) -> None:
    result = evaluate_cluster(transactions_df, "vendor")

    assert result.status == CheckStatus.FAILED
    assert result.reason_code == ReasonCode.SPELLING_CLUSTERS_DETECTED
    assert result.metrics["cluster_count"] >= 1


def test_levenshtein_ignores_numeric_variants_and_flags_typos(
    transactions_df: pd.DataFrame,
) -> None:
    result = evaluate_levenshtein(transactions_df, "sku", max_distance=1)

    assert result.status == CheckStatus.FAILED
    assert result.reason_code == ReasonCode.TYPOGRAPHICAL_NEAR_MATCH
    pairs = result.metrics["pairs"]
    assert any(
        p["source"] == "SKU-101" and p["target"] == "SKV-101" for p in pairs
    )


def test_pattern_detects_whitespace_and_symbols(
    transactions_df: pd.DataFrame,
) -> None:
    result = evaluate_patterns(
        transactions_df,
        "desc",
        check_whitespace=True,
        check_special_chars=True,
    )

    assert result.status == CheckStatus.FAILED
    assert result.reason_code == ReasonCode.PATTERN_ANOMALIES_FOUND
    assert result.metrics["total_violations"] > 0
