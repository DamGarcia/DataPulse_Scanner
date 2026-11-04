"""Runtime execution context bridging in-memory DataFrames and out-of-core DuckDB engines.

This module implements the core Hexagonal Architecture adapter context. It encapsulates
the database connection, registered virtual table metadata, dataset specifications,
and underlying Pandas DataFrame buffers to allow zero-copy analytical execution.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd

from src.datapulse.config.specifications import SuiteSpec


@dataclass(frozen=True)
class QualityGateExecutionContext:
    """Encapsulates runtime resources and virtual view bindings for a single validation run.
    
    Guarantees that DuckDB analytical queries operate on an isolated read-only
    view without mutating or re-allocating the underlying in-memory Pandas DataFrame.
    
    Attributes:
        duckdb_connection: Active DuckDB connection handle (in-memory or persistent).
        virtual_table_identifier: Name under which the tabular dataset is registered as a virtual view.
        suite_specification: Complete declarative SuiteSpec governing the current validation run.
        dataset_identifier: Logical identifier or UPN of the dataset being evaluated.
        tabular_dataframe: Underlying Pandas DataFrame reference for fallback algorithmic evaluators.
    """

    duckdb_connection: Any  # duckdb.DuckDBPyConnection
    virtual_table_identifier: str
    suite_specification: SuiteSpec
    dataset_identifier: str
    tabular_dataframe: pd.DataFrame

    def get_in_memory_dataframe(self) -> pd.DataFrame:
        """Provide direct read access to the untouched in-memory Pandas DataFrame.
        
        Used by granular algorithmic evaluators (e.g., Levenshtein distance, regex anomaly scans)
        that require vectorized Python string processing rather than relational SQL aggregations.
        
        Returns:
            pd.DataFrame: The original, immutable DataFrame instance.
        """
        return self.tabular_dataframe

    def execute_sql_query(self, sql_query: str) -> pd.DataFrame:
        """Execute a read-only analytical SQL query against the virtual DuckDB table.
        
        Leverages DuckDB's vectorized query execution engine to run high-throughput scans
        and aggregations directly over the virtual view, returning results as a Pandas DataFrame.
        
        Args:
            sql_query: ANSI SQL query string targeting `self.virtual_table_identifier`.
            
        Returns:
            pd.DataFrame: Query result set materialized as a Pandas DataFrame.
        """
        return self.duckdb_connection.execute(sql_query).df()
