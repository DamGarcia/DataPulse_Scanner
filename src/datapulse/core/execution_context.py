"""Execution context holding active DuckDB connections and spec metadata."""

from dataclasses import dataclass

import duckdb

from datapulse.models.specifications import SuiteSpec


@dataclass(frozen=True)
class ExecutionContext:
    """Encapsulates shared runtime resources passed through the check lifecycle."""

    con: duckdb.DuckDBPyConnection
    view_name: str
    suite: SuiteSpec
    dataset_name: str
