"""DatasetSource implementation for zero-copy DuckDB table and query registration."""

from dataclasses import dataclass
from pathlib import Path
import re
import duckdb

from datapulse.execution.sources import DatasetSource
from datapulse.spec.specifications import DuckDBDatasetSpec


@dataclass(frozen=True)
class DuckDBDatasetSource(DatasetSource):
    """
    Adapts a DuckDBDatasetSpec to the DatasetSource interface by exposing
    a native DuckDB table or SQL query as a virtual view.
    """

    spec: DuckDBDatasetSpec

    def register_view(self, con: duckdb.DuckDBPyConnection, view_name: str) -> None:
        """Register the target table or query as a virtual view in `con`."""
        # Guard against invalid SQL identifiers on the output view name
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", view_name):
            raise ValueError(f"Unsafe view identifier: {view_name!r}")

        catalog_prefix = ""

        # If an external .duckdb file is specified, attach it safely under a deterministic alias
        if self.spec.database is not None:
            db_path = Path(self.spec.database)
            if not db_path.exists():
                raise FileNotFoundError(f"DuckDB database file not found: {db_path}")

            alias = f"src_{self.spec.name}"
            ro_clause = " (READ_ONLY)" if self.spec.read_only else ""
            # Parameterize file path to prevent SQL injection via filesystem paths
            con.execute(
                f"ATTACH IF NOT EXISTS ? AS {alias}{ro_clause}",
                [str(db_path.resolve())],
            )
            catalog_prefix = f"{alias}."

        # Project only requested columns if specified in BaseDatasetSpec, otherwise all columns
        projection = (
            ", ".join(f'"{col}"' for col in self.spec.columns)
            if self.spec.columns
            else "*"
        )
        limit_clause = (
            f" LIMIT {self.spec.sample_size}" if self.spec.sample_size else ""
        )

        if self.spec.table_name is not None:
            # Quote validated identifiers to preserve case sensitivity and prevent collisions
            relation = (
                f'{catalog_prefix}"{self.spec.schema_name}"."{self.spec.table_name}"'
            )
            source_sql = f"SELECT {projection} FROM {relation}{limit_clause}"
        else:
            # Wrap user SQL in a subquery so column projection and sample_size apply uniformly
            source_sql = f"SELECT {projection} FROM ({self.spec.sql_query}) AS _sub{limit_clause}"

        # Use CREATE OR REPLACE TEMP VIEW so session views don't pollute persistent catalogs
        con.execute(f'CREATE OR REPLACE TEMP VIEW "{view_name}" AS {source_sql}')
