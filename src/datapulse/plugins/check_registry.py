"""Register built-in check types and their corresponding evaluator classes."""

from collections.abc import Iterable
from dataclasses import dataclass

from datapulse.checks.builtin_checks import RowCountCheck, UniqueCountCheck
from datapulse.checks.cross_table_comparison import CrossTableComparisonCheck
from datapulse.checks.domain_rule_scan import DomainRuleScanCheck
from datapulse.checks.levenshtein_near_match import LevenshteinNearMatchCheck
from datapulse.checks.normalization_cluster import NormalizationClusterCheck
from datapulse.checks.not_null import NotNullCheck
from datapulse.checks.numeric_drift import NumericBaselineDriftCheck
from datapulse.checks.pattern_anomaly import PatternAnomalyCheck
from datapulse.checks.schema_regression import SchemaRegressionCheck
from datapulse.core.check_contract import BaseCheck
from datapulse.core.check_telemetry import sanitize_text
from datapulse.core.common import ReasonCode
from datapulse.core.registry import BaseRegistry, DuplicateRegistrationError
from datapulse.spec.specifications import BUILTIN_CHECK_TYPES, CheckSpec

ENTRY_POINT_GROUP = "datapulse.checks"


@dataclass(frozen=True)
class CheckResolutionIssue:
    """A check spec whose evaluator cannot be resolved during suite preflight."""

    check_name: str
    check_type: str
    reason_code: ReasonCode
    message: str


class CheckRegistry(BaseRegistry[str, type[BaseCheck]]):
    """Maps check type identifiers to concrete evaluator classes."""

    def __init__(self) -> None:
        """Initialize the registry and register built-in checks."""
        super().__init__(namespace="checks")
        self._register_builtins()
        self._discover_plugins(ENTRY_POINT_GROUP, reject_duplicates=True)

    def register(
        self, key: str, handler: type[BaseCheck], *, allow_override: bool = False
    ) -> None:
        """Register a check without replacing an existing type."""
        if key in self._registry:
            existing = self._registry[key]
            default_source = (
                f"built-in {existing!r}"
                if key in BUILTIN_CHECK_TYPES
                else f"registered check {existing!r}"
            )
            source = self._registration_sources.get(key, default_source)
            raise DuplicateRegistrationError(
                f"[checks] Duplicate registration for {key!r}: "
                f"{source} conflicts with check {handler!r}."
            )
        if isinstance(handler, type) and issubclass(handler, BaseCheck):
            BaseCheck.validate_lifecycle(handler)
        super().register(key, handler, allow_override=allow_override)

    def validate_specs(
        self, specs: Iterable[CheckSpec]
    ) -> tuple[CheckResolutionIssue, ...]:
        """Report unresolved check types without constructing or evaluating checks."""
        issues: list[CheckResolutionIssue] = []
        for spec in specs:
            if spec.type in BUILTIN_CHECK_TYPES:
                continue

            plugin_failures = self._plugin_failures_for(spec.type)
            if plugin_failures:
                causes = "; ".join(
                    f"{failure.exception_type}: {failure.message}"
                    for failure in plugin_failures
                )
                issues.append(
                    CheckResolutionIssue(
                        check_name=spec.name,
                        check_type=spec.type,
                        reason_code=ReasonCode.PLUGIN_LOAD_FAILED,
                        message=sanitize_text(
                            f"Failed to load check type {spec.type!r} from "
                            f"{plugin_failures[0].entry_point}: {causes}"
                        ),
                    )
                )
                continue

            try:
                check_cls = self.resolve(spec.type)
            except KeyError:
                discovery_failure = self._plugin_discovery_failure_for(
                    ENTRY_POINT_GROUP
                )
                if discovery_failure is not None:
                    issues.append(
                        CheckResolutionIssue(
                            check_name=spec.name,
                            check_type=spec.type,
                            reason_code=ReasonCode.PLUGIN_LOAD_FAILED,
                            message=sanitize_text(
                                f"Could not discover check plugins: "
                                f"{discovery_failure.exception_type}: "
                                f"{discovery_failure.message}"
                            ),
                        )
                    )
                    continue

                issues.append(
                    CheckResolutionIssue(
                        check_name=spec.name,
                        check_type=spec.type,
                        reason_code=ReasonCode.UNKNOWN_CHECK_TYPE,
                        message=f"No check evaluator registered for type {spec.type!r}.",
                    )
                )
            else:
                if not isinstance(check_cls, type) or not issubclass(
                    check_cls, BaseCheck
                ):
                    issues.append(
                        CheckResolutionIssue(
                            check_name=spec.name,
                            check_type=spec.type,
                            reason_code=ReasonCode.PLUGIN_LOAD_FAILED,
                            message=sanitize_text(
                                f"Registered handler for type {spec.type!r} must be "
                                f"a BaseCheck subclass, got {check_cls!r}."
                            ),
                        )
                    )

        return tuple(issues)

    def _register_builtins(self) -> None:
        """Register built-in check implementations."""
        self.register("cross_table_comparison", CrossTableComparisonCheck)
        self.register("cluster_detection", NormalizationClusterCheck)
        self.register("levenshtein_match", LevenshteinNearMatchCheck)
        self.register("data_pattern_anomaly", PatternAnomalyCheck)
        self.register("domain_rule_scan", DomainRuleScanCheck)
        self.register("schema_regression", SchemaRegressionCheck)
        self.register("drift", NumericBaselineDriftCheck)
        self.register("unique", UniqueCountCheck)
        self.register("row_count", RowCountCheck)
        self.register("not_null", NotNullCheck)
