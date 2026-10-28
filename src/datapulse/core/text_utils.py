"""Execution context holding active DuckDB connection, Pandas views, and spec metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import duckdb
import pandas as pd

from src.datapulse.config.specifications import SuiteSpec


@dataclass(frozen=True)
class ExecutionContext:
    """Encapsulates shared runtime resources passed through the check lifecycle."""

    con: duckdb.DuckDBPyConnection
    view_name: str
    suite: SuiteSpec
    dataset_name: str
    dataframe: Optional[pd.DataFrame] = field(default=None)

    def get_dataframe(self) -> pd.DataFrame:
        """Return the pre-loaded DataFrame or query it out-of-core from the active DuckDB view."""
        if self.dataframe is not None:
            return self.dataframe
        return self.con.execute(f"SELECT * FROM {self.view_name}").df()
