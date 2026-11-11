"""Runtime execution context bridging in-memory DataFrames and out-of-core DuckDB engines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import pandas as pd

# Annotation-only imports: keeping them out of runtime removes any circular-import
if TYPE_CHECKING:
    import duckdb

    from datapulse.spec.specifications import SuiteSpec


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

    @classmethod
    def initialize_context(
        cls,
        connection: duckdb.DuckDBPyConnection,
        view_name: str,
        spec: SuiteSpec,
        target_path: str,
        dataframe: pd.DataFrame | None = None,
    ) -> QualityGateExecutionContext:
        """Initialize the execution context with a guaranteed non-null SuiteSpec.

        Converted to a classmethod so orchestrators can instantiate the context
        statically without requiring a pre-existing instance reference (`self`).
        """
        # Default to an empty DataFrame if none is provided, allowing flexibility for pure SQL runs while supporting hybrid evaluators.
        resolved_df = dataframe if dataframe is not None else pd.DataFrame()

        return cls(
            duckdb_connection=connection,
            virtual_table_identifier=view_name,
            suite_specification=spec,  # Passed valid SuiteSpec object instead of None
            dataset_identifier=target_path,
            tabular_dataframe=resolved_df,
        )
