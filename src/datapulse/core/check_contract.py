"""Defines the unified BaseCheck abstract contract combining three-stage lifecycle
orchestration, polymorphic spec instantiation, controlled execution boundaries,
timing instrumentation, and normalized exception handling.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any, Self, final

from pydantic import TypeAdapter

from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_exceptions import (
    CheckConfigurationError,
    CheckResultError,
    CheckValidationError,
)
from datapulse.core.check_result import ALLOWED_REASONS, CheckResult
from datapulse.core.check_telemetry import (
    DIAGNOSTIC_KEYS,
    RESERVED_METRIC_KEYS,
    assemble_metrics,
    build_error_diagnostics,
    sanitize_text,
    to_json_value,
)
from datapulse.core.common import CheckStatus, Identifier, ReasonCode, Severity
from datapulse.spec.specifications import CheckSpec, PluginCheckSpec

# Built once at import time: TypeAdapter construction compiles a validator, which is
# too costly to repeat per check instance.
_IDENTIFIER_ADAPTER: TypeAdapter[str] = TypeAdapter(Identifier)


class BaseCheck(ABC):
    """Unified abstract contract for all DataPulse validation checks."""

    # Prevent untyped plugin `params` dicts from colliding with core audit identity fields
    _RESERVED_PLUGIN_KEYS: frozenset[str] = frozenset({"name", "severity"})

    def __init__(
        self,
        name: str,  # Human-readable identifier for reporting and audit records
        severity: Severity,  # Business impact classification for failures
    ) -> None:
        """Initialize and validate check metadata constraints."""
        if not name or not name.strip():
            raise ValueError("Check name cannot be empty.")

        if not isinstance(severity, Severity):
            raise TypeError("severity must be a Severity value.")

        stripped = name.strip()
        # Fail at construction, not at evaluate(): CheckResult enforces `Identifier` on
        # check_name, so an invalid name would otherwise crash `_error_result` itself,
        # the one code path that must never raise. pydantic's ValidationError subclasses
        # ValueError, so callers catching ValueError keep working.
        _IDENTIFIER_ADAPTER.validate_python(stripped)

        self._name = stripped
        self._severity = severity
        self._logger = logging.getLogger(self.__class__.__name__)
        self._plugin_column_selection: tuple[
            tuple[str, ...] | None, tuple[str, ...]
        ] | None = None

    @property
    def name(self) -> str:
        """Returns the logical name of the check."""
        return self._name

    @property
    def severity(self) -> Severity:
        """Returns the business severity assigned to the check."""
        return self._severity

    @property
    def logger(self) -> logging.Logger:
        """Provides a logger for derived implementations."""
        return self._logger

    @classmethod
    def _validate_runtime_deps(
        cls,
        runtime_deps: dict[str, Any],
        *,
        allowed_keys: frozenset[str] = frozenset(),
    ) -> None:
        """Reject unexpected keyword arguments passed via runtime_deps."""
        unexpected = sorted(set(runtime_deps) - allowed_keys)
        if unexpected:
            raise TypeError(
                f"{cls.__name__}.from_spec() got unexpected runtime_deps: {unexpected}"
            )

    @classmethod
    def from_spec(
        cls,
        spec: CheckSpec,
        **runtime_deps: Any,
    ) -> Self:
        """Construct a check instance from a declarative CheckSpec."""
        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())

        if not isinstance(spec, PluginCheckSpec):
            raise TypeError(
                f"{cls.__name__} uses the default PluginCheckSpec loader and cannot "
                f"instantiate from {type(spec).__name__}. Override `from_spec` for built-in specs."
            )

        collisions = cls._RESERVED_PLUGIN_KEYS & spec.params.keys()
        if collisions:
            raise ValueError(
                f"Plugin check {spec.name!r} params use reserved keys: "
                f"{sorted(collisions)}"
            )

        check = cls(
            name=spec.name,
            severity=spec.severity,
            **spec.params,
        )
        BaseCheck._bind_plugin_column_selection(check, spec)
        return check

    def _bind_plugin_column_selection(self, spec: PluginCheckSpec) -> None:
        self._plugin_column_selection = (spec.columns, spec.exclude_columns)

    @staticmethod
    def _elapsed_ms(start_time: float) -> int:
        return max(0, round((time.perf_counter() - start_time) * 1000))

    @staticmethod
    def _validate_run_output(
        raw_output: Any,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Validate and normalize the tuple returned by `run_check()`."""
        if not isinstance(raw_output, tuple) or len(raw_output) != 4:
            raise CheckResultError(
                "run_check() must return a 4-tuple of "
                "(status, reason_code, message, metrics)."
            )

        status, reason_code, message, raw_metrics = raw_output

        if not isinstance(status, CheckStatus):
            raise CheckResultError(
                f"run_check() status must be a CheckStatus, got {type(status).__name__}."
            )
        if reason_code is not None and not isinstance(reason_code, ReasonCode):
            raise CheckResultError(
                f"run_check() reason_code must be ReasonCode or None, "
                f"got {type(reason_code).__name__}."
            )
        # Pairing check mirrors CheckResult._reason_matches_status. Doing it here turns a
        # plugin's contract violation into a CheckResultError inside the run_check stage,
        # instead of a pydantic ValidationError raised later, outside any try block.
        if reason_code not in ALLOWED_REASONS[status]:
            raise CheckResultError(
                f"run_check() returned reason_code {reason_code!r}, "
                f"which is invalid for status {status.value}."
            )
        if not isinstance(message, str):
            raise CheckResultError(
                f"run_check() message must be a str, got {type(message).__name__}."
            )
        if raw_metrics is None:
            normalized_metrics: dict[str, Any] = {}
        elif isinstance(raw_metrics, Mapping):
            normalized_metrics = {
                sanitize_text(str(k), max_len=256): to_json_value(v)
                for k, v in raw_metrics.items()
            }
        else:
            raise CheckResultError(
                f"run_check() metrics must be a Mapping or None, "
                f"got {type(raw_metrics).__name__}."
            )

        return status, reason_code, message, normalized_metrics

    @staticmethod
    def _validate_post_output(enriched: Any) -> CheckResult:
        """Ensure `post_check()` returns a valid `CheckResult` instance."""
        if not isinstance(enriched, CheckResult):
            raise CheckResultError(
                f"post_check() must return a CheckResult instance, "
                f"got {type(enriched).__name__}."
            )
        return enriched

    @staticmethod
    def _split_metrics(
        metrics: Mapping[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Partition a metrics mapping into (summary, diagnostics)."""
        # `CheckResult.metrics` is already a plain dict (pydantic coerces it), so no
        # isinstance/cast guard is needed. Reserved keys are re-derived by
        # `assemble_metrics`, so only non-reserved keys survive as summary; diagnostics
        # are carried forward so errors recorded by `post_check` are not lost.
        summary = {k: v for k, v in metrics.items() if k not in RESERVED_METRIC_KEYS}
        diagnostics = {k: v for k, v in metrics.items() if k in DIAGNOSTIC_KEYS}
        return summary, diagnostics

    def _error_result(
        self,
        *,
        status: CheckStatus,
        reason_code: ReasonCode,
        message: str,
        exc: Exception,
        stage: str,
        start_time: float,
        stage_timings_ms: dict[str, int],
        summary_metrics: Mapping[str, Any] | None = None,
    ) -> CheckResult:
        normalized_summary = (
            {str(k): to_json_value(v) for k, v in summary_metrics.items()}
            if summary_metrics
            else None
        )
        diagnostics = build_error_diagnostics(
            exc,
            stage=stage,
            summary_metrics=normalized_summary,
        )
        metrics = assemble_metrics(
            summary_metrics=normalized_summary,
            diagnostics=diagnostics,
            stage_timings_ms=stage_timings_ms,
        )
        return CheckResult(
            check_name=self._name,
            check_type=self.__class__.__name__,
            severity=self._severity,
            status=status,
            reason_code=reason_code,
            message=sanitize_text(message),
            metrics=metrics,
            duration_ms=self._elapsed_ms(start_time),
        )

    @abstractmethod
    def pre_check(
        self,
        context: QualityGateExecutionContext,
    ) -> None:
        """Validate execution prerequisites (e.g., column presence in catalog)."""
        raise NotImplementedError

    @abstractmethod
    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        """Execute core validation logic and return raw status tuples."""
        raise NotImplementedError

    def post_check(
        self,
        context: QualityGateExecutionContext,
        result: CheckResult,
    ) -> CheckResult:
        """Enrich the validation result before publication."""
        return result

    @staticmethod
    def validate_lifecycle(check_type: type[BaseCheck]) -> None:
        """Reject checks that replace the shared lifecycle."""
        if check_type.evaluate is not BaseCheck.evaluate:
            raise TypeError(
                f"{check_type.__name__} must not override BaseCheck.evaluate; "
                "implement pre_check, run_check, and post_check instead."
            )

    @final
    def evaluate(
        self,
        context: QualityGateExecutionContext,
    ) -> CheckResult:
        """Execute the complete check lifecycle within a controlled execution boundary."""
        start_time = time.perf_counter()
        stage_timings_ms: dict[str, int] = {}

        # Stage 1: Prerequisite validation
        stage_start = time.perf_counter()
        try:
            if self._plugin_column_selection is not None:
                columns, exclusions = self._plugin_column_selection
                if columns is not None or exclusions:
                    context = context.with_column_selection(columns, exclusions)
            self.pre_check(context)
        except (CheckConfigurationError, ValueError) as exc:
            stage_timings_ms["pre_check"] = self._elapsed_ms(stage_start)
            return self._error_result(
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.CONFIGURATION_INVALID,
                message=f"Invalid check configuration: {exc}",
                exc=exc,
                stage="pre_check",
                start_time=start_time,
                stage_timings_ms=stage_timings_ms,
            )
        except Exception as exc:
            stage_timings_ms["pre_check"] = self._elapsed_ms(stage_start)
            is_structural = isinstance(exc, (CheckValidationError, KeyError))
            return self._error_result(
                status=CheckStatus.FAILED if is_structural else CheckStatus.ERROR,
                reason_code=ReasonCode.COLUMN_MISSING
                if is_structural
                else ReasonCode.DATASET_NOT_FOUND,
                message=f"Prerequisite check failed: {exc}",
                exc=exc,
                stage="pre_check",
                start_time=start_time,
                stage_timings_ms=stage_timings_ms,
            )

        stage_timings_ms["pre_check"] = self._elapsed_ms(stage_start)

        # Stage 2: Core validation execution
        stage_start = time.perf_counter()
        try:
            raw_output = self.run_check(context)
            status, reason_code, message, run_summary = self._validate_run_output(
                raw_output
            )
        except Exception as exc:
            stage_timings_ms["run_check"] = self._elapsed_ms(stage_start)
            return self._error_result(
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message=f"Check execution failed due to an internal error: {exc}",
                exc=exc,
                stage="run_check",
                start_time=start_time,
                stage_timings_ms=stage_timings_ms,
            )
        stage_timings_ms["run_check"] = self._elapsed_ms(stage_start)

        # Safe to construct unguarded: status/reason pairing was validated in stage 2.
        initial_result = CheckResult(
            check_name=self._name,
            check_type=self.__class__.__name__,
            severity=self._severity,
            status=status,
            reason_code=reason_code,
            message=message,
            metrics=assemble_metrics(
                summary_metrics=run_summary,
                stage_timings_ms=stage_timings_ms,
            ),
            duration_ms=self._elapsed_ms(start_time),
        )

        # Stage 3: Post-check enrichment hook (`post_check` wins on summary key collisions)
        stage_start = time.perf_counter()
        try:
            enriched_raw = self.post_check(context, initial_result)
            enriched = self._validate_post_output(enriched_raw)
        except Exception as exc:
            stage_timings_ms["post_check"] = self._elapsed_ms(stage_start)
            return self._error_result(
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message=f"Post-check enrichment failed due to an internal error: {exc}",
                exc=exc,
                stage="post_check",
                start_time=start_time,
                stage_timings_ms=stage_timings_ms,
                summary_metrics=run_summary,
            )
        stage_timings_ms["post_check"] = self._elapsed_ms(stage_start)

        # Stage 4: Final merge, inside the boundary so no exception can escape evaluate()
        stage_start = time.perf_counter()
        try:
            post_summary, prior_diagnostics = self._split_metrics(enriched.metrics)
            final_metrics = assemble_metrics(
                summary_metrics=post_summary,
                diagnostics=prior_diagnostics or None,
                stage_timings_ms=stage_timings_ms,
            )
            return CheckResult(
                check_name=enriched.check_name,
                check_type=enriched.check_type,
                severity=enriched.severity,
                status=enriched.status,
                reason_code=enriched.reason_code,
                message=enriched.message,
                metrics=final_metrics,
                duration_ms=self._elapsed_ms(start_time),
            )
        except Exception as exc:
            stage_timings_ms["finalize"] = self._elapsed_ms(stage_start)
            return self._error_result(
                status=CheckStatus.ERROR,
                reason_code=ReasonCode.ENGINE_ERROR,
                message=f"Result finalization failed due to an internal error: {exc}",
                exc=exc,
                stage="finalize",
                start_time=start_time,
                stage_timings_ms=stage_timings_ms,
                summary_metrics=run_summary,
            )
