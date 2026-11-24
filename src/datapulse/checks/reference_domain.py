"""
Validates column values against an approved reference domain

Architectural Role:
Enforces domain integrity rules for reference data validation, master data
governance, and lookup-domain compliance checks using the unified check lifecycle.
"""

from __future__ import annotations

from collections.abc import Iterable
from difflib import SequenceMatcher
from typing import Any, Self

from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import (
    CheckStatus,
    ReasonCode,
    Severity,
)
from datapulse.execution.runtime_execution_context import QualityGateExecutionContext
from datapulse.spec.specifications import CheckSpec, CrossTableComparisonCheckSpec

MAX_DIAGNOSTIC_VALUES = 50
MAX_UNAPPROVED_SAMPLE = 10
MAX_FUZZY_REFERENCE_SIZE = 10_000


def normalize_domain_value(value: Any) -> str:
    """Normalizes values for domain comparison (ignores whitespace and case)."""
    return str(value).strip().casefold()


def find_best_match(
    value: str,  # Value requiring a suggestion
    candidates: Iterable[str],  # Approved reference values
) -> tuple[str | None, float]:
    """Finds the most similar candidate value using sequence matching."""
    best_match: str | None = None
    best_score = 0.0
    normalized_value = value.casefold()

    for candidate in candidates:
        score = SequenceMatcher(
            None,
            normalized_value,
            candidate.casefold(),
        ).ratio()

        if score > best_score:
            best_score = score
            best_match = candidate

    return best_match, best_score


class ReferenceDomainCheck(BaseCheck):
    """Validates dataset values against an approved reference domain.

    Responsibilities:
    - Stage 1 (pre_check): Validate target column presence, non-emptiness, and valid bounds for mismatch and fuzzy-tolerance ratios.
    - Stage 2 (run_check): Evaluate distinct column values against approved reference domains, compute mismatch rations, and run bounded near-match diagnostics.
    - Stage 3 (post_check): Enrich standardized quality-gate results.
    """

    def __init__(
        self,
        name: str = "reference_domain_validation",
        severity: Severity = Severity.CRITICAL,
        *,
        column: str,
        approved_values: Iterable[str],
        max_mismatch_ratio: float = 0.0,
        fuzzy_tolerance: float = 0.85,
        include_value_samples: bool = False,
        **kwargs: Any,
    ) -> None:
        """Initialize the reference domain evaluator with configuration constraints."""
        super().__init__(name=name, severity=severity)
        self.column = column
        self.approved_values = list(approved_values)
        self.max_mismatch_ratio = max_mismatch_ratio
        self.fuzzy_tolerance = fuzzy_tolerance
        self.include_value_samples = include_value_samples
        self.extra_kwargs = kwargs

        # Pre-compile lookup set for high-performance set membership checks
        self._approved_lookup = {
            normalize_domain_value(v) for v in self.approved_values
        }
        self._approved_display_values = [str(v).strip() for v in self.approved_values]

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        if not isinstance(spec, CrossTableComparisonCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects CrossTableComparisonCheckSpec, got {type(spec).__name__}."
            )
        # ExecutionEngine currently forwards schema_baseline=None for all checks; ignore only that key.
        cls._validate_runtime_deps(
            runtime_deps,
            allowed_keys=frozenset({"approved_values", "schema_baseline"}),
        )
        approved_values = runtime_deps.get("approved_values")
        if approved_values is None:
            raise ValueError(f"{cls.__name__} requires 'approved_values' in runtime_deps.")
        return cls(
            name=spec.name,
            severity=spec.severity,
            column=spec.compare_columns[0],
            approved_values=approved_values,
            max_mismatch_ratio=spec.max_mismatch_ratio,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        """Stage 1: Validate structural prerequisites before core execution.

        Raises:
            ValueError: If column is missing or configuration parameters are out of bounds.
        """
        df = context.get_in_memory_dataframe()

        if not self.column or not self.column.strip():
            #
            raise ValueError("Target column identifier cannot be empty.")

        if self.column not in df.columns:
            # Fail fast if target column does not exist in the dataframe
            raise ValueError(f"Column '{self.column}' does not exist in the dataset.")

        if not 0.0 <= self.max_mismatch_ratio <= 1.0:
            # Determine the range of how much inccorrect data is allowed before failing the check
            raise ValueError("max_mismatch_ratio must be between 0.0 and 1.0.")

        if not 0.0 <= self.fuzzy_tolerance <= 1.0:
            # Determine the range of how similar a value must be to an approved reference to be considered a "near match"
            raise ValueError("fuzzy_tolerance must be between 0.0 and 1.0.")

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Stage 2: Execute core reference domain evaluation against dataframe column."""
        df = context.get_in_memory_dataframe()
        target_values = df[self.column].dropna().astype(str).str.strip()
        unique_values = list(target_values.unique())

        if not unique_values:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{self.column}' contains no non-null values.",
                {
                    "total_records": len(df),
                    "unapproved_count": 0,
                },
            )

        unapproved_values = [
            val
            for val in unique_values
            if normalize_domain_value(val) not in self._approved_lookup
        ]

        mismatch_ratio = len(unapproved_values) / len(unique_values)

        if mismatch_ratio <= self.max_mismatch_ratio:
            return (
                CheckStatus.PASSED,
                None,
                f"Column '{self.column}' complies with the approved reference domain.",
                {
                    "unique_checked": len(unique_values),
                    "unapproved_count": len(unapproved_values),
                    "mismatch_ratio": round(mismatch_ratio, 4),
                },
            )

        fuzzy_diagnostics: dict[str, dict[str, Any]] = {}

        # Bound diagnostic work to prevent excessive execution costs for large domains
        if len(self._approved_display_values) <= MAX_FUZZY_REFERENCE_SIZE:
            for val in unapproved_values[:MAX_DIAGNOSTIC_VALUES]:
                match, score = find_best_match(val, self._approved_display_values)

                if match and score >= self.fuzzy_tolerance:
                    fuzzy_diagnostics[val] = {
                        "suggested_match": match,
                        "similarity": round(score, 3),
                    }

        metrics: dict[str, Any] = {
            "unapproved_count": len(unapproved_values),
            "total_unique": len(unique_values),
            "mismatch_ratio": round(mismatch_ratio, 4),
            "fuzzy_near_matches": fuzzy_diagnostics,
        }

        if self.include_value_samples:
            metrics["unapproved_sample"] = list(dict.fromkeys(unapproved_values))[
                :MAX_UNAPPROVED_SAMPLE
            ]

        return (
            CheckStatus.FAILED,
            ReasonCode.UNAPPROVED_VALUE_FOUND,
            f"Found {len(unapproved_values)} unapproved distinct value(s) in column '{self.column}'.",
            metrics,
        )
