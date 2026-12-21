"""Evaluate domain-specific pattern rules against relation rows."""

from __future__ import annotations

from typing import Any, Self

from datapulse.checks._domain_rule_scan import scan_domain_rules
from datapulse.context.runtime_execution_context import QualityGateExecutionContext
from datapulse.core.check_contract import BaseCheck
from datapulse.core.common import CheckStatus, ReasonCode, Severity
from datapulse.spec.specifications import (
    CheckSpec,
    DomainRuleScanCheckSpec,
)


class DomainRuleScanCheck(BaseCheck):
    """Evaluate fixed domain-value rules and UOM comparisons."""

    def __init__(
        self,
        name: str = "domain_rule_scan_check",
        severity: Severity = Severity.WARNING,
        *,
        uom_comparison_table: str | None = None,
    ) -> None:
        super().__init__(name=name, severity=severity)
        self.uom_comparison_table = uom_comparison_table

    @classmethod
    def from_spec(cls, spec: CheckSpec, **runtime_deps: Any) -> Self:
        cls._validate_runtime_deps(runtime_deps, allowed_keys=frozenset())
        if not isinstance(spec, DomainRuleScanCheckSpec):
            raise TypeError(
                f"{cls.__name__} expects DomainRuleScanCheckSpec, "
                f"got {type(spec).__name__}."
            )
        return cls(
            name=spec.name,
            severity=spec.severity,
            uom_comparison_table=spec.uom_comparison_table,
        )

    def pre_check(self, context: QualityGateExecutionContext) -> None:
        context.format_relation()
        context.get_table_columns()

    def run_check(
        self,
        context: QualityGateExecutionContext,
    ) -> tuple[CheckStatus, ReasonCode | None, str, dict[str, Any]]:
        return scan_domain_rules(context, self.uom_comparison_table)
