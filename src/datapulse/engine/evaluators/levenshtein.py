"""Evaluates values for pairwise typographical near-matches while filtering numeric variants."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.text_utils import lev_distance
from src.datapulse.engine.evaluators.pandas_base_evaluator import BaseEvaluator


class LevenshteinEvaluator(BaseEvaluator):
    """Check 3: Pairwise near-matches, filtering valid numeric variants."""

    check_name: str = "pairwise_levenshtein_check"
    check_type: str = "levenshtein_match"

    def _is_numeric_variant(self, val_a: str, val_b: str) -> bool:
        """Determines if the difference is strictly numeric (e.g., 'BATCH-1' vs 'BATCH-2')."""
        num_a: str = "".join(re.findall(r"\d+", val_a))
        num_b: str = "".join(re.findall(r"\d+", val_b))
        text_a: str = re.sub(r"\d+", "", val_a)
        text_b: str = re.sub(r"\d+", "", val_b)
        return text_a == text_b and num_a != num_b

    def run_check(
        self,
        df: pd.DataFrame,
        column: str,
        *,
        max_distance: int = 1,
        max_distinct_threshold: int = 2000,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        unique_values: list[str] = sorted(
            [str(v).strip() for v in df[column].dropna().unique() if str(v).strip()]
        )
        n: int = len(unique_values)

        if n > max_distinct_threshold:
            return (
                CheckStatus.FAILED,
                ReasonCode.ENGINE_ERROR,
                f"Cardinality ({n}) exceeds limit ({max_distinct_threshold}) for pairwise checks.",
                {"distinct_count": n},
            )

        typo_pairs: list[dict[str, Any]] = []
        for i in range(n):
            for j in range(i + 1, n):
                val_a: str = unique_values[i]
                val_b: str = unique_values[j]

                if abs(len(val_a) - len(val_b)) > max_distance:
                    continue

                if self._is_numeric_variant(val_a, val_b):
                    continue

                dist: int = lev_distance(val_a, val_b)
                if 0 < dist <= max_distance:
                    typo_pairs.append({
                        "source": val_a,
                        "target": val_b,
                        "edit_distance": dist,
                    })

        if not typo_pairs:
            return (
                CheckStatus.PASSED,
                None,
                f"No typographical near-matches found in column '{column}'.",
                {"unique_evaluated": n, "pair_count": 0},
            )

        metrics: dict[str, Any] = {
            "pair_count": len(typo_pairs),
            "pairs": typo_pairs[:20],
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.TYPOGRAPHICAL_NEAR_MATCH,
            f"Detected {len(typo_pairs)} typographical near-match anomaly pair(s) in column '{column}'.",
            metrics,
        )


def evaluate_levenshtein(
    df: pd.DataFrame,
    column: str,
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for LevenshteinEvaluator."""
    return LevenshteinEvaluator().evaluate(df=df, column=column, severity=severity, **kwargs)
