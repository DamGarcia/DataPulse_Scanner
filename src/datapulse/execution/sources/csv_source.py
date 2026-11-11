"""CSV dataset source adapter using DuckDB read_csv."""

from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from datapulse.execution.sources.dataset_source import DatasetSource


@dataclass(frozen=True)
class CsvDatasetSource(DatasetSource):
    """A dataset source that reads from a CSV file using DuckDB's read_csv function."""

    path: Path
    delimiter: str = ","
    header: bool = True
    encoding: str = "utf8"
    sample_size: int = -1
    columns_dtype: dict[str, str] = field(default_factory=dict)
    ignore_errors: bool = False
    strict_mode: bool = True
    null_padding: bool = False

    def register_view(self, con: duckdb.DuckDBPyConnection, view_name: str) -> None:
        """Register a DuckDB view pointing to the CSV file with out-of-core pushdown."""
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset CSV file not found: {self.path}")

        # Construct DuckDB read_csv argument list dynamically
        kwargs = [
            f"delim='{self.delimiter}'",
            f"header={str(self.header).lower()}",
            f"encoding='{self.encoding}'",
            f"sample_size={self.sample_size}",
            f"ignore_errors={str(self.ignore_errors).lower()}",
            f"strict_mode={str(self.strict_mode).lower()}",
            f"null_padding={str(self.null_padding).lower()}",
        ]

        # Handle explicit column type overrides (disables auto-detection for specified columns)
        if self.columns_dtype:
            struct_pairs = ", ".join(
                f"'{col}': '{dtype}'" for col, dtype in self.columns_dtype.items()
            )
            kwargs.append(f"columns={{{struct_pairs}}}")
        else:
            kwargs.append("auto_detect=true")

        args_string = ", ".join(kwargs)
        query = f"""
            CREATE OR REPLACE VIEW {view_name} AS
            SELECT * FROM read_csv(?, {args_string})
        """
        con.execute(query, [str(self.path.absolute())])
