"""Register built-in check types and their corresponding evaluator classes."""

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
from datapulse.core.registry import BaseRegistry


class CheckRegistry(BaseRegistry[str, type[BaseCheck]]):
    """Maps check type identifiers to concrete evaluator classes."""

    def __init__(self) -> None:
        """Initialize the registry and register built-in checks."""
        super().__init__(
            namespace="checks",
            entry_point_group="datapulse.checks",
        )
        self._register_builtins()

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
