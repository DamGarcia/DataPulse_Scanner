"""Evaluates values for normalization clusters indicating alternate casing or punctuation."""

from __future__ import annotations

import re
from collections import defaultdict
from typing import Any

import pandas as pd

from src.datapulse.core.models.common import CheckStatus, ReasonCode, Severity
from src.datapulse.core.models.results import CheckResult
from src.datapulse.engine.evaluators.pandas_base_evaluator import BaseEvaluator


class ClusterEvaluator(BaseEvaluator):
    """Check 2: Normalization clustering for alternate casing and punctuation spellings."""

    check_name: str = "categorical_cluster_check"
    check_type: str = "cluster_detection"

    def _normalize_key(self, text: str) -> str:
        """Strip punctuation, normalize whitespace, and convert to lowercase."""
        return re.sub(r"[^\w\s]", "", text).lower().strip()

    def run_check(
        self,
        df: pd.DataFrame,
        column: str,
        *,
        min_cluster_similarity: float = 0.7,
        **kwargs: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        unique_vals: list[str] = [
            str(val).strip()
            for val in df[column].dropna().unique()
            if str(val).strip()
        ]

        normalized_buckets: dict[str, set[str]] = defaultdict(set)
        for val in unique_vals:
            norm_key: str = self._normalize_key(val)
            normalized_buckets[norm_key].add(val)

        spelling_clusters: list[dict[str, Any]] = [
            {
                "normalized_key": key,
                "variants": sorted(list(variants)),
                "variant_count": len(variants),
            }
            for key, variants in normalized_buckets.items()
            if len(variants) > 1
        ]

        if not spelling_clusters:
            return (
                CheckStatus.PASSED,
                None,
                f"No spelling clustering anomalies detected in column '{column}'.",
                {"unique_inspected": len(unique_vals), "cluster_count": 0},
            )

        metrics: dict[str, Any] = {
            "cluster_count": len(spelling_clusters),
            "clusters": spelling_clusters[:20],
        }

        return (
            CheckStatus.FAILED,
            ReasonCode.SPELLING_CLUSTERS_DETECTED,
            f"Detected {len(spelling_clusters)} distinct spelling cluster anomaly(s) in column '{column}'.",
            metrics,
        )


def evaluate_cluster(
    df: pd.DataFrame,
    column: str,
    severity: Severity = Severity.CRITICAL,
    **kwargs: Any,
) -> CheckResult:
    """Convenience functional wrapper for ClusterEvaluator."""
    return ClusterEvaluator().evaluate(df=df, column=column, severity=severity, **kwargs)
