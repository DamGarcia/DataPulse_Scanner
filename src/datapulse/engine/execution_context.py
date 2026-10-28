"""Defines the execution context bridging in-memory DataFrames and out-of-core DuckDB queries."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from src.datapulse.config.specifications import SuiteSpec


@dataclass(frozen=True)
class QualityGateExecutionContext:
    """Encapsulates shared runtime resources for a single validation run.
    
    Guarantees that DuckDB analytical queries operate on an isolated read-only
    view without mutating or re-allocating the underlying Pandas DataFrame.
    """

    duckdb_connection: Any  # duckdb.DuckDBPyConnection
    virtual_table_identifier: str
    suite_specification: SuiteSpec
    dataset_identifier: str
    tabular_dataframe: pd.DataFrame

    def get_in_memory_dataframe(self) -> pd.DataFrame:
        """Provide access to the untouched in-memory Pandas DataFrame."""
        return self.tabular_dataframe

    def execute_sql_query(self, sql_query: str) -> pd.DataFrame:
        """Execute a read-only analytical SQL query against the virtual DuckDB table."""
        return self.duckdb_connection.execute(sql_query).df()
