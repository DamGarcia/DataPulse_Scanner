"""Runtime execution context bridging in-memory DataFrames and out-of-core DuckDB engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

# Annotation-only imports: keeping them out of runtime removes any circular-import
# risk between engine/ and core/ and avoids loading pandas just to define a dataclass.
if TYPE_CHECKING:
    import duckdb
    import pandas as pd

    from datapulse.core.services.config.specifications import SuiteSpec


@dataclass(frozen=True)
class QualityGateExecutionContext:
    """Runtime resources and virtual view bindings for a single validation run.

    Attributes:
        duckdb_connection: Active DuckDB connection handle.
        virtual_table_identifier: Name the DataFrame is registered under in DuckDB.
        suite_specification: Declarative SuiteSpec governing this run.
        dataset_identifier: Logical identifier of the dataset being evaluated.
        tabular_dataframe: Pandas DataFrame for algorithmic (non-SQL) evaluators.
    """

    duckdb_connection: duckdb.DuckDBPyConnection
    virtual_table_identifier: str
    suite_specification: SuiteSpec
    dataset_identifier: str
    tabular_dataframe: pd.DataFrame

    # One stored fact, two read names: a property cannot be forgotten at
    # construction time or drift out of sync with virtual_table_identifier.
    @property
    def view_name(self) -> str:
        """Alias for `virtual_table_identifier`."""
        return self.virtual_table_identifier

    @property
    def con(self) -> duckdb.DuckDBPyConnection:
        """Alias for the active connection, for check implementations using `context.con`."""
        return self.duckdb_connection

    def get_in_memory_dataframe(self) -> pd.DataFrame:
        """Return the in-memory DataFrame for vectorized Python evaluators."""
        return self.tabular_dataframe

    def execute_sql_query(self, sql_query: str) -> pd.DataFrame:
        """Run a read-only SQL query against the registered view, returned as a DataFrame."""
        return self.duckdb_connection.execute(sql_query).df()
