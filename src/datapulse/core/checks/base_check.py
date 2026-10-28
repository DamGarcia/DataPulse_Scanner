"""Abstract base contract enforcing the three-stage check lifecycle."""

from abc import ABC, abstractmethod

from src.datapulse.engine.execution_context import ExecutionContext
from src.datapulse.core.models.results import CheckResult
from src.datapulse.core.models.common import Severity


class BaseCheck(ABC):
    """Abstract strategy contract for all DataPulse validation checks."""

    def __init__(self, name: str, severity: Severity) -> None:
        self.name = name
        self.severity = severity

    @abstractmethod
    def pre_check(self, context: ExecutionContext) -> None:
        """Stage 1: Verify structural prerequisites (e.g., column existence).

        Raises:
            ValueError: If required columns or views are missing from the context.
        """
        pass

    @abstractmethod
    def execute(self, context: ExecutionContext) -> CheckResult:
        """Stage 2: Execute vectorized DuckDB queries and compute validation metrics.

        Note: Guaranteed never to execute if pre_check raises an exception.
        """
        pass

    def post_check(self, context: ExecutionContext, result: CheckResult) -> CheckResult:
        """Stage 3: Post-process results, attach diagnostics, and format logs."""
        return result
